"""NH F1 (docs/newhand_live_proposal.md): per registry hand, the hand loads in KITE's runtime (patched loader, robot model on our
adapter URDF) and in MuJoCo (KITE's tabletop scene with the patch's generic floating builder), and the actuated joint list
(after mimic handling) maps one-to-one onto the offline bank's coordinates. Run from the KITE root with KITE's environment and
our repo's src on PYTHONPATH. Usage: python check_f1.py <out json> [registry keys...]"""
import json, sys
from pathlib import Path
from types import SimpleNamespace

import mujoco

sys.path.insert(0, ".")
from experiment import rollout_gt_contacts as rollout  # noqa: E402
from experiment.tabletop_sim.robot import get_embodiment_spec  # noqa: E402
from experiment.tabletop_sim.scene import build_tabletop_spec  # noqa: E402
from getkite.closed_loop.j1_rollout_adapter import hand_bank  # noqa: E402

reg = json.loads(Path("experiment/conf/nh_hands_registry.json").read_text())
out = {}
for key in sys.argv[2:] or list(reg):
    r = {"hand": reg[key]["hand"]}
    try:
        rt = rollout._load_online_low_level_runtime(
            low_level_config_path=Path("conf/kite.yaml"), low_level_checkpoint_path=Path("checkpoints/decoder/release.pt"),
            low_level_manipulator=key, low_level_use_ema=True, device="cpu")
        names = list(rt.robot_model.pk_chain.get_joint_parameter_names())
        r["kite_runtime"] = {"loaded": True, "robot_path": str(rt.robot_model.robot_path), "dof": int(rt.robot_model.dof),
                             "local_dof": int(rt.local_dof)}
        es = get_embodiment_spec(key); g = es.groups[0]
        spec, _ = build_tabletop_spec(embodiment=key)
        m = spec.compile()
        act_joints = [m.joint(m.actuator_trnid[a, 0]).name for a in range(m.nu)]
        r["mujoco"] = {"loaded": True, "nq": int(m.nq), "nu": int(m.nu), "ngeom": int(m.ngeom)}
        bank, desc, kite_names, expand = hand_bank(SimpleNamespace(low_level_manipulator=key, robot_model=rt.robot_model,
                                                                   local_dof=rt.local_dof), ".")
        full = kite_names[6:]
        checks = {
            "runtime_dof_eq_robot_model_dof": int(rt.local_dof) == int(rt.robot_model.dof) == 6 + len(full),
            "sim_hand_joints_eq_kite_joints": list(g.effector_joint_names) == full,
            "sim_root_joints_are_wuji": list(g.arm_joint_names) == ["right_pos_x", "right_pos_y", "right_pos_z", "right_rot_x", "right_rot_y", "right_rot_z"],
            "every_sim_joint_actuated_once": sorted(act_joints) == sorted(list(g.arm_joint_names) + full) and len(set(act_joints)) == len(act_joints),
            "bank_coords_map_onto_kite_joints": [full[i] for i in expand["idx"]] == list(desc.coords),
            "couplings_expanded_by_adapter": [(full[c], full[s], mu, o) for c, s, mu, o in expand["couplings"]],
        }
        r["checks"] = checks
        r["pass"] = all(v for k, v in checks.items() if k != "couplings_expanded_by_adapter")
    except Exception as exc:  # noqa: BLE001
        r["pass"] = False; r["error"] = f"{type(exc).__name__}: {exc}"
    out[key] = r
    print(key, "PASS" if r["pass"] else f"FAIL {r.get('error', r.get('checks'))}", flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
