"""Edits KITE 1361595's runtime for NH option A (docs/newhand_live_proposal.md, Aryan 2026-12-01 ~22:00): the hard-coded floating-
hand sets and name tables also accept the hands listed in experiment/conf/nh_hands_registry.json. Every change is an addition to
a set / table, or a new branch taken only for a registry key; with no registry file every function takes exactly its shipped
path (F0 checks this). Run once on a clean KITE clone; `git diff` of the result is kite_patch/nh_kite_runtime.patch, which
apply_kite_patch.sh applies (this script is kept for review only). Usage: python make_patch_edits.py <KITE root>"""
import sys
from pathlib import Path

K = Path(sys.argv[1])


def reader(parents):
    return (f"\n\ndef _nh_registry() -> dict:\n"
            f"    \"\"\"GETyourKITE NH (newhand_live_proposal option A): added floating hands; {{}} without the registry file.\"\"\"\n"
            f"    import json\n"
            f"    path = Path(__file__).resolve().parents[{parents}] / \"experiment\" / \"conf\" / \"nh_hands_registry.json\"\n"
            f"    return json.loads(path.read_text()) if path.exists() else {{}}\n")


def edit(rel, pairs):
    p = K / rel; t = p.read_text()
    for old, new in pairs:
        if t.count(old) != 1:
            raise SystemExit(f"{rel}: anchor found {t.count(old)} times: {old[:80]!r}")
        t = t.replace(old, new)
    p.write_text(t); print("edited", rel)


# 1. robot.py: registry hands appended to EMBODIMENTS (Wuji's control-group layout; root joints / actuators as Wuji's)
edit("experiment/tabletop_sim/robot.py", [(
    "\n\ndef get_embodiment_spec(key: str = \"marvin_wuji\") -> EmbodimentSpec:",
    reader(2) + '''


for _key, _e in _nh_registry().items():
    EMBODIMENTS[_key] = EmbodimentSpec(
        key=_key,
        robot_xml_path=Path(__file__).resolve().parents[2] / _e["sim_xml"],
        groups=(
            ControlGroupSpec(
                name="right",
                arm_joint_names=tuple(_e["root_joints"]),
                arm_actuator_names=tuple(f"{n}_position" for n in _e["root_joints"]),
                ee_site_name="right_palm",
                arm_home_q=(0.0,) * len(_e["root_joints"]),
                effector_joint_names=tuple(_e["hand_joints"]),
                effector_actuator_names=tuple(f"{n}_position" for n in _e["hand_joints"]),
                effector_home_q=(0.0,) * len(_e["hand_joints"]),
                effector_home_ctrl=(0.0,) * len(_e["hand_joints"]),
                effector_action="joint_position",
            ),
        ),
        root_body_name=_e["root_body"],
        root_body_pos=(0.0, 0.0, 0.0),
    )


def get_embodiment_spec(key: str = "marvin_wuji") -> EmbodimentSpec:''')])

SCENE_BUILDER = '''

def _build_floating_nh_hand_spec(
    robot_xml: Path,
    embodiment_spec,
    *,
    contact_friction: tuple[float, float, float] = WUJIHAND_CONTACT_FRICTION,
) -> mujoco.MjSpec:
    """GETyourKITE NH: an added floating hand with Wuji's floating-hand physics (the steps and constants of
    _build_floating_wujihand_spec); collision geoms = the source's group-3 geoms, with Wuji's contact friction / condim.
    Registry "physics": "source" (NH stage 2b LEAP bodies): only the floating-root convention is applied; the finger joints'
    dynamics and every geom's contact parameters stay as in the hand's MJCF (Menagerie's)."""

    spec = mujoco.MjSpec.from_file(str(robot_xml))
    for camera in list(spec.cameras):
        spec.delete(camera)
    for light in list(spec.lights):
        spec.delete(light)
    spec.compiler.balanceinertia = True
    spec.compiler.fusestatic = False
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.default.geom.contype = 1
    spec.default.geom.conaffinity = 1
    spec.default.geom.condim = 3
    spec.default.joint.armature = 0.0
    spec.default.joint.damping = [0.0, 0.0, 0.0]
    spec.default.joint.frictionloss = 0.0
    _set_all_body_gravcomp(spec, gravcomp=1.0)
    group = embodiment_spec.groups[0]
    _configure_floating_root_joint_ranges(spec, tuple(group.arm_joint_names), ALLEGRO_ROOT_CTRL_RANGES)
    _configure_joint_dynamics(
        spec, tuple(group.arm_joint_names), armature=FLOATING_ROOT_JOINT_ARMATURE, damping=FLOATING_ROOT_JOINT_DAMPING
    )
    if _nh_registry().get(embodiment_spec.key, {}).get("physics") == "source":
        return spec
    _configure_joint_dynamics(
        spec, tuple(group.effector_joint_names), armature=WUJIHAND_HAND_JOINT_ARMATURE, damping=WUJIHAND_HAND_JOINT_DAMPING
    )
    for joint_name in group.effector_joint_names:
        joint = _find_joint(spec, joint_name)
        if joint is not None:
            joint.frictionloss = WUJIHAND_HAND_JOINT_FRICTIONLOSS
    for geom in spec.geoms:
        if int(geom.group) == 3:
            geom.contype = 1
            geom.conaffinity = 1
            geom.friction = [float(x) for x in contact_friction]
            geom.condim = WUJIHAND_CONTACT_CONDIM
        else:
            geom.contype = 0
            geom.conaffinity = 0
    return spec'''

WUJI_BRANCH = '''        elif embodiment_spec.key == "wujihand_right":
            spec = _build_floating_wujihand_spec(
                robot_xml,
                contact_friction=tuple(float(x) for x in wujihand_contact_friction),
            )
'''
NH_BRANCH = '''        elif embodiment_spec.key in _nh_registry():
            spec = _build_floating_nh_hand_spec(
                robot_xml,
                embodiment_spec,
                contact_friction=tuple(float(x) for x in wujihand_contact_friction),
            )
'''
# 2. scene.py: generic floating builder for registry hands = Wuji's floating physics, collision = source group-3 geoms
edit("experiment/tabletop_sim/scene.py", [
    (WUJI_BRANCH + "        else:", WUJI_BRANCH + NH_BRANCH + "        else:"),
    ("\n\ndef _configure_wujihand_contact_geoms(", reader(2) + SCENE_BUILDER + "\n\n\ndef _configure_wujihand_contact_geoms("),
])

# 3. rollout_gt_contacts.py: the three hard-coded floating-hand sets also accept registry hands
edit("experiment/rollout_gt_contacts.py", [
    ('    if embodiment in {"allegro_right", "barrett", "wujihand_right"}:\n        _main_floating_robot_model_hand(cfg)',
     '    if embodiment in {"allegro_right", "barrett", "wujihand_right"} or embodiment in _nh_registry():\n        _main_floating_robot_model_hand(cfg)'),
    ('    if embodiment not in {"allegro_right", "barrett", "wujihand_right"}:\n        raise ValueError(f"Unsupported floating hand embodiment={embodiment!r}")',
     '    if embodiment not in {"allegro_right", "barrett", "wujihand_right"} and embodiment not in _nh_registry():\n        raise ValueError(f"Unsupported floating hand embodiment={embodiment!r}")'),
    ('    if embodiment in {"allegro_right", "barrett"}:\n        return embodiment\n    raise ValueError(\n        f"Cannot infer low-level manipulator',
     '    if embodiment in {"allegro_right", "barrett"}:\n        return embodiment\n    if embodiment in _nh_registry():\n        return embodiment\n    raise ValueError(\n        f"Cannot infer low-level manipulator'),
    ("\n\ndef _low_level_manipulator_from_high_cfg(", reader(1) + "\n\ndef _low_level_manipulator_from_high_cfg("),
])

# 4. task_start_pose.py: registry hands resolve to their own start-pose file (rule 2)
edit("experiment/task_start_pose.py", [(
    "\n\n@dataclass(frozen=True)\nclass StartPoseResolution:",
    reader(1) + "\n\nfor _key, _e in _nh_registry().items():\n    _EMBODIMENT_ALIASES[_key] = _key\n"
    "    _TASK_START_POSE_STEMS[_key] = f\"nh_{_e['hand']}\"\n    _OLD_START_POSE_RELATIVES[_key] = (\"./\" + _e[\"start_pose\"],)\n"
    "\n\n@dataclass(frozen=True)\nclass StartPoseResolution:")])

# 5. trace_capture.py: trace slug per registry hand
edit("experiment/tabletop_sim/trace_capture.py", [(
    '    "robotiq_gripper_stick_armless": "robotiq_stick",\n}\n',
    '    "robotiq_gripper_stick_armless": "robotiq_stick",\n}\n' + reader(2)
    + "\n\nfor _key, _e in _nh_registry().items():\n    _EMBODIMENT_SLUGS[_key] = f\"nh_{_e['hand']}\"\n")])

# 6. robot_model.py: registry hand names resolve to our adapter URDF (rule 4)
edit("robot_model/robot_model.py", [(
    "\n\n_MANO_ROBOT_NAME_CANDIDATES: Dict[str, str] = {",
    reader(1) + "\n\nfor _key, _e in _nh_registry().items():\n    _PUBLIC_ROBOT_NAME_CANDIDATES[_key] = (_e[\"robot_model_name\"],)\n"
    "\n\n_MANO_ROBOT_NAME_CANDIDATES: Dict[str, str] = {")])

# 7. embodiments.py: registry hands get the wujihand_right support entry (same capabilities, their own display name)
edit("experiment/embodiments.py", [(
    '''    registry = runtime_config(OmegaConf.load(registry_path))
    if OmegaConf.select(registry, "embodiments", default=None) is None:
        raise ValueError(f"Embodiment registry is missing an 'embodiments' section: {registry_path}")
    return registry''',
    '''    registry = runtime_config(OmegaConf.load(registry_path))
    if OmegaConf.select(registry, "embodiments", default=None) is None:
        raise ValueError(f"Embodiment registry is missing an 'embodiments' section: {registry_path}")
    for key, nh in _nh_registry().items():  # GETyourKITE NH: added floating hands, Wuji's support entry
        if key not in registry.embodiments and "wujihand_right" in registry.embodiments:
            entry = OmegaConf.create(OmegaConf.to_container(registry.embodiments.wujihand_right))
            entry.display_name = f"Floating {nh['hand']} right hand (GETyourKITE NH)"
            registry.embodiments[key] = entry
    return registry''')] )
edit("experiment/embodiments.py", [("\n\nfrom paper_config import runtime_config\n", "\n\nfrom paper_config import runtime_config\n" + reader(1) + "\n")])

# 8. rollout_gt_contacts.py: the low-level runtime for a registry hand. KITE's released decoder has one head per training hand
#    and none for these; the runtime is built with the wujihand_right head object (its generic meta: robot_model_kwargs {},
#    surface 4096 points, hand_points_fps 32), the registry hand's robot model, and local_dof = that robot model's dof. The
#    head is never called on these hands: J1 decoders replace the prediction (GETyourKITE j1_rollout_adapter), and our runner
#    refuses KITE's own decoder on them.
edit("experiment/rollout_gt_contacts.py", [
    ('''    cotrain_meta = _peek_cotrain_meta(resolved_ckpt)
    if cotrain_meta is not None:
        low_policy, ckpt_resolved, low_meta, low_cfg_resolved = _load_cotrain_low_level_policy(
            low_cfg,
            checkpoint_path=str(resolved_ckpt),
            device=device_t,
            prefer_ema=bool(low_level_use_ema),
            selected_manipulator=str(low_level_manipulator),
            cotrain_meta=cotrain_meta,
        )''',
     '''    cotrain_meta = _peek_cotrain_meta(resolved_ckpt)
    nh_hand = str(low_level_manipulator) in _nh_registry()
    if cotrain_meta is not None:
        low_policy, ckpt_resolved, low_meta, low_cfg_resolved = _load_cotrain_low_level_policy(
            low_cfg,
            checkpoint_path=str(resolved_ckpt),
            device=device_t,
            prefer_ema=bool(low_level_use_ema),
            selected_manipulator="wujihand_right" if nh_hand else str(low_level_manipulator),
            cotrain_meta=cotrain_meta,
        )
        if nh_hand:  # GETyourKITE NH: no KITE head for an added hand; runtime only (the head is never called)
            low_meta = {k: v for k, v in dict(low_meta).items() if k != "action_dim"}
            low_meta["robot_name"] = str(low_level_manipulator)'''),
])
