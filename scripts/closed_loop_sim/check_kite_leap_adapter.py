"""F3-K for the KITE row on nominal LEAP (docs/leap_live_plan.md, amendment 2026-12-12): a live run of B0-ds through
KiteLeapRolloutAdapter against the offline B0 path. Tolerances as F3 (t <= 1e-5 m, R <= 1e-4, qc <= 1e-4, couplings <= 1e-6):
  1. saved intents = KITE's oracle latents of the episode; KITE's release psi re-encodes them (<= 1e-4);
  2. B0-ds's psi (psi frozen) re-encodes the same contacts (<= 1e-4);
  3. the offline B0 path (KiteHead: to_kite_q -> predict_kite with KITE's LEAP template tokens -> from_kite_q, the G4 setting)
     on the run's recorded states (the adapter's recorded coordinate map) and saved intents reproduces the live predictions.
    python scripts/closed_loop_sim/check_kite_leap_adapter.py --run OUT        (writes OUT/kite_leap_check.json)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
from getkite.closed_loop.j1_rollout_adapter import wrist_matrix  # noqa: E402
from getkite.closed_loop.kite_shadow_adapter import leap_kite_step, load_leap_kite  # noqa: E402
from getkite.decoder import paths  # noqa: E402
from getkite.decoder.train_scratch import FrozenPsi  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--run", type=Path, required=True)
    run = ap.parse_args().run.resolve()
    meta = json.loads((run / "j1_adapter.json").read_text())
    trace = np.load(run / "j1_actions.npz")
    result = np.load(next(run.glob("kite_results_placing_*.npz")), allow_pickle=False)
    assert str(result["action_decoder"]) == "j1" and len(result["source_indices"]) == 1
    assert not any(str(e) for e in result["error_messages"])
    assert int(meta.get("calls_per_control_step", 1)) == 1
    assert len(trace["q_before"]) == int(result["completed_steps"].sum()) == meta["decoder_calls"]
    root = Path(paths.get("KITE_ROOT"))
    source = torch.load(str(result["contact_source_pt_path"]), map_location="cpu", weights_only=False)
    ep = int(result["contact_episode_indices"][0]); ends = source["episode_ends"]
    rows = slice(int(ends[ep - 1]) if ep else 0, int(ends[ep]))
    data = source["data"]; saved = data["latent_action"][rows].numpy()
    np.testing.assert_array_equal(saved, trace["intent"])
    cloud = data["contact_action"][rows]; valid = data["contact_action_valid_mask"][rows]
    z_rel = FrozenPsi(str(root / "checkpoints/decoder/release.pt"), str(root))(cloud[..., :3], cloud[..., 3:6], valid).numpy()
    kh, d = load_leap_kite(meta["checkpoint"], torch.device("cpu"))
    with torch.no_grad():
        z_b0 = kh.latent(cloud[..., :3], cloud[..., 3:6], valid).cpu().numpy()
    q = trace["q_before"]; qp = trace["q_pred"]
    ex = meta.get("nh_expand"); idx = ex["idx"] if ex else list(range(q.shape[1] - 6))
    assert len(idx) == 16
    with torch.no_grad():
        W, J = leap_kite_step(kh, torch.from_numpy(wrist_matrix(q)), torch.from_numpy(q[:, :3]),
                              torch.from_numpy(q[:, 6:][:, idx]), torch.from_numpy(saved))
    tol = {"t": 1e-5, "R": 1e-4, "qc": 1e-4}
    errors = {"t": float(np.abs(W[:, :3, 3].numpy() - qp[:, :3]).max()),
              "R": float(np.abs(W[:, :3, :3].numpy() - wrist_matrix(qp)).max()),
              "qc": float(np.abs(J.numpy() - qp[:, 6:][:, idx]).max())}
    cpl = max([float(np.abs(qp[:, 6 + c] - (o + m * qp[:, 6 + s])).max()) for c, s, m, o in (ex or {}).get("couplings", [])] or [0.0])
    e_rel, e_b0 = float(np.abs(z_rel - saved).max()), float(np.abs(z_b0 - saved).max())
    passed = all(errors[k] <= tol[k] for k in tol) and cpl <= 1e-6 and e_rel <= 1e-4 and e_b0 <= 1e-4
    report = {"passed": passed, "manipulator": meta["manipulator"], "control_steps": len(q), "saved_intents_match_exactly": True,
              "release_psi_reencode_max_error": e_rel, "b0ds_psi_reencode_max_error": e_b0, "tolerances": tol,
              "offline_b0_max_errors": errors, "coupling_expansion_max_error": cpl, "coords": meta["coords"],
              "kite_joint_order": meta["kite_joint_order"], "geometry": meta["fk_check"], "success": bool(result["success"][0])}
    (run / "kite_leap_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit("F3-K FAILED")


if __name__ == "__main__":
    main()
