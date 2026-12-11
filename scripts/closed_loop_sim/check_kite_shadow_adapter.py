"""F3-K: check a live Shadow run of the KITE-Shadow row (B4-Shadow via KiteShadowRolloutAdapter) against the offline B4 path.

    python scripts/closed_loop_sim/check_kite_shadow_adapter.py --run OUT

docs/nh2_live_plan.md, amendment 2026-12-11 (KITE row of Part C). Mirrors F3 (check_j1_adapter.py check_nh), tolerances
as written there (t <= 1e-5 m, R <= 1e-4, qc <= 1e-4, coupled children = expansion <= 1e-6):
  1. the saved intents equal KITE's oracle latents of the episode, and KITE's release psi re-encodes them (<= 1e-4);
  2. B4's own psi (its base checkpoint, psi frozen) re-encodes the same contacts to the same latents (<= 1e-4), so the
     head sees the latent it was trained with;
  3. the offline guard's bank (sha256-equal hand files) maps KITE's joints onto our coordinates, and the offline B4 path
     (ShadowKite.to_kite -> B4 head -> ShadowKite.from_kite, as kite_shadow.py eval) on the run's recorded states and saved
     intents reproduces the adapter's predictions;
  4. the descriptor's files are sha256-equal to the offline B4 evaluation's (docs/shadow_stage2/kite_b4.json paths).
Writes OUT/kite_shadow_check.json; exits non-zero if any check fails.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for d in ("scripts/decoder/benchmark", "scripts/decoder/diagnostics", "scripts/closed_loop_sim"):
    sys.path.insert(0, str(REPO / d))
from getkite.closed_loop.j1_rollout_adapter import wrist_matrix  # noqa: E402
from getkite.closed_loop.kite_shadow_adapter import load_shadow_kite  # noqa: E402
from getkite.decoder import paths  # noqa: E402
from getkite.decoder.train_scratch import FrozenPsi, build_bank  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    a = ap.parse_args(); run = a.run.resolve()
    from check_j1_adapter import benchmark_spec
    meta = json.loads((run / "j1_adapter.json").read_text())
    trace = np.load(run / "j1_actions.npz")
    result = np.load(next(run.glob("kite_results_placing_*.npz")), allow_pickle=False)
    assert str(result["action_decoder"]) == "j1" and len(result["source_indices"]) == 1
    assert not any(str(e) for e in result["error_messages"])
    assert int(meta.get("calls_per_control_step", 1)) == 1
    assert len(trace["q_before"]) == int(result["completed_steps"].sum()) == meta["decoder_calls"]
    ks = meta["kite_shadow"]

    # 1. intents
    root = Path(paths.get("KITE_ROOT"))
    source = torch.load(str(result["contact_source_pt_path"]), map_location="cpu", weights_only=False)
    ep = int(result["contact_episode_indices"][0]); ends = source["episode_ends"]
    rows = slice(int(ends[ep - 1]) if ep else 0, int(ends[ep]))
    data = source["data"]
    saved = data["latent_action"][rows].numpy()
    np.testing.assert_array_equal(saved, trace["intent"])
    cloud = data["contact_action"][rows]; valid = data["contact_action_valid_mask"][rows]
    psi = FrozenPsi(str(root / "checkpoints/decoder/release.pt"), str(root))
    z_rel = psi(cloud[..., :3], cloud[..., 3:6], valid).numpy()

    # 2. B4's psi; 4. descriptor files = offline B4 evaluation's
    sk, d = load_shadow_kite(meta["checkpoint"], torch.device("cpu"))
    with torch.no_grad():
        z_b4 = sk.kh.latent(cloud[..., :3], cloud[..., 3:6], valid).cpu().numpy()
    off = json.loads((REPO / "docs/shadow_stage2/kite_b4.json").read_text())
    files_equal = (Path(off["checkpoint"]).resolve() == Path(d["base"]).resolve()
                   and Path(off["head"]).resolve() == Path(d["head"]).resolve()
                   and sha(d["base"]) == ks["base_sha256"] and sha(d["head"]) == ks["head_sha256"])

    # 3. offline path on the recorded states
    manip = meta["manipulator"]; spec = benchmark_spec(manip)
    ex = meta["nh_expand"]; idx = ex["idx"]; full = meta["joint_order"][6:]
    same_files = sha(spec["urdf"]) == sha(meta["urdf"]) and sha(spec["template"]) == sha(ex["bank_template"])
    bank = build_bank({"surface_sampling": "hand_frame", "robots": [spec]}, torch.device("cpu"))
    coords = list(bank.descs[0].coords); order_ok = coords == [full[i] for i in idx]
    sk.bind(coords); nj = len(coords)
    q = trace["q_before"]; qp = trace["q_pred"]
    qc = torch.zeros(len(q), bank.coord_valid.shape[1], dtype=torch.float64); qc[:, :nj] = torch.from_numpy(q[:, 6:][:, idx]).double()
    R1 = torch.from_numpy(wrist_matrix(q)).float(); t1 = torch.from_numpy(q[:, :3])
    with torch.no_grad():
        qn = sk.kh.predict_kite(torch.from_numpy(saved), sk.to_kite(R1, t1, qc).float())
        R, t, qco = sk.from_kite(qn, nj)
    tol = {"t": 1e-5, "R": 1e-4, "qc": 1e-4}
    errors = {"t": float(np.abs(t.numpy() - qp[:, :3]).max()), "R": float(np.abs(R.numpy() - wrist_matrix(qp)).max()),
              "qc": float(np.abs(qco.numpy() - qp[:, 6:][:, idx]).max())}
    cpl_err = max([float(np.abs(qp[:, 6 + c] - (o + m * qp[:, 6 + s])).max()) for c, s, m, o in ex["couplings"]] or [0.0])
    e_rel, e_b4 = float(np.abs(z_rel - saved).max()), float(np.abs(z_b4 - saved).max())
    passed = (all(errors[k] <= tol[k] for k in tol) and cpl_err <= 1e-6 and e_rel <= 1e-4 and e_b4 <= 1e-4
              and same_files and order_ok and files_equal)
    report = {"passed": passed, "manipulator": manip, "control_steps": len(q), "saved_intents_match_exactly": True,
              "release_psi_reencode_max_error": e_rel, "b4_psi_reencode_max_error": e_b4,
              "descriptor_files_equal_offline_b4": files_equal, "offline_hand_files_sha256_equal": same_files,
              "offline_coords_map_onto_kite_joints": order_ok, "tolerances": tol, "offline_b4_max_errors": errors,
              "coupling_expansion_max_error": cpl_err, "geometry": meta["fk_check"], "success": bool(result["success"][0])}
    (run / "kite_shadow_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit("F3-K FAILED")


if __name__ == "__main__":
    main()
