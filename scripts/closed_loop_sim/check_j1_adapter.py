"""Check a J1 live-sim run (demo_task_j1.py --decoder j1) against our benchmark's own J1 inference path.

    python scripts/closed_loop_sim/check_j1_adapter.py --run OUT

The analogue of Janice's verify_cf3e_rollout.py J1 check, for any hand: the hand's bank is built exactly as our
benchmark builds it (train_scratch.build_bank from the benchmark's robot spec: Allegro / Barrett from
configs/decoder/scratch/c3_psi50k_10x_wrist.json, Wuji = crossbody_heldout_eval.WUJI, joint order from the exported
records' coords), the checkpoint is loaded with transfer_benchmark.load_system, and its predictions on the run's
recorded states and saved intents are compared with the adapter's (t, R, qc; tolerance 2e-5). Also checks that the
saved intents equal KITE's oracle latents and that KITE's psi re-encodes them, and reports the adapter's check_fk.
Needs GETKITE_DATA (the records' coords: multifamily_pilot/*_train.npz, multifamily_heldout/wujihand_right_bank.npz).
Writes OUT/j1_check.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for d in ("scripts/decoder/benchmark", "scripts/decoder/diagnostics"):
    sys.path.insert(0, str(REPO / d))
from getkite.closed_loop.j1_rollout_adapter import wrist_matrix  # noqa: E402
from getkite.decoder import paths  # noqa: E402
from getkite.decoder.train_scratch import FrozenPsi, build_bank  # noqa: E402


def benchmark_spec(manip):
    if manip.startswith("nh_leap_") and manip.endswith("_right"):  # NH 2b: the offline leapval105 pool's hand dir ($GETKITE_DATASET)
        from getkite.decoder import paths as _p
        reg = json.loads((Path(_p.get("KITE_ROOT")) / "experiment/conf/nh_hands_registry.json").read_text())[manip]
        return {"kind": "leap", "hand_dir": _p.expand(f"${{GETKITE_DATASET}}/hands/{reg['leap_id']}")}
    if manip.startswith("nh_") and manip.endswith("_right"):  # NH: the offline guard's spec (external_hands_eval.spec; $GETKITE_EXTERNAL)
        from external_hands_eval import spec
        return spec(manip[3:-6])
    if manip == "wujihand_right":
        from crossbody_heldout_eval import WUJI
        return dict(WUJI)
    base = json.loads((REPO / "configs/decoder/scratch/c3_psi50k_10x_wrist.json").read_text())
    return paths.expand(next(r for r in base["robots"] if r.get("robot") == manip))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    a = ap.parse_args(); run = a.run.resolve()
    from transfer_benchmark import load_system
    meta = json.loads((run / "j1_adapter.json").read_text())
    trace = np.load(run / "j1_actions.npz")
    result = np.load(next(run.glob("kite_results_placing_*.npz")), allow_pickle=False)
    assert str(result["action_decoder"]) == "j1" and len(result["source_indices"]) == 1
    assert not any(str(e) for e in result["error_messages"])
    calls = int(meta.get("calls_per_control_step", 1))
    assert len(trace["q_before"]) == int(result["completed_steps"].sum()) == meta["decoder_calls"] // calls
    if calls != 1:  # the benchmark check below replays single calls; refinement chains are not re-checked here
        raise SystemExit(f"check_j1_adapter checks 1-call runs; this run used {calls} calls per step")
    root = Path(paths.get("KITE_ROOT"))
    source = torch.load(str(result["contact_source_pt_path"]), map_location="cpu", weights_only=False)
    ep = int(result["contact_episode_indices"][0]); ends = source["episode_ends"]
    rows = slice(int(ends[ep - 1]) if ep else 0, int(ends[ep]))
    data = source["data"]
    saved = data["latent_action"][rows].numpy()
    np.testing.assert_array_equal(saved, trace["intent"])
    psi = FrozenPsi(str(root / "checkpoints/decoder/release.pt"), str(root))
    cloud = data["contact_action"][rows]
    z = psi(cloud[..., :3], cloud[..., 3:6], data["contact_action_valid_mask"][rows]).numpy()
    np.testing.assert_allclose(z, saved, atol=1e-4, rtol=1e-4)

    manip = meta["manipulator"]
    spec = benchmark_spec(manip)
    if "nh_expand" in meta:
        return check_nh(run, meta, trace, result, spec, saved, z, load_system)
    coords_bench = json.loads(str(np.load(spec["coords_npz"])["meta"]))["coords"] if spec.get("coords_npz") else spec["coords"]
    order_ok = coords_bench == meta["joint_order"][6:]
    if not order_ok:
        raise SystemExit(f"benchmark joint order differs from KITE's action order: {coords_bench} vs {meta['joint_order'][6:]}")
    if Path(spec["urdf"]).resolve() != Path(meta["urdf"]).resolve() or Path(spec["template"]).resolve() != Path(meta["surface_template"]).resolve():
        raise SystemExit(f"benchmark hand files differ: {spec['urdf']} / {spec['template']} vs {meta['urdf']} / {meta['surface_template']}")
    bank = build_bank({"surface_sampling": "hand_frame", "robots": [spec]}, torch.device("cpu"))
    nj = len(coords_bench)
    system, _ = load_system("j1", {"kind": "j1", "ckpt": meta["checkpoint"]}, torch.device("cpu"), "hand_frame")
    q = trace["q_before"]
    qc = torch.zeros(len(q), bank.coord_valid.shape[1]); qc[:, :nj] = torch.from_numpy(q[:, 6:])
    g = SimpleNamespace(qc1=qc, R1=torch.from_numpy(wrist_matrix(q)).float(), t1=torch.from_numpy(q[:, :3]))
    with torch.no_grad():
        predicted = system.predict(bank, torch.zeros(len(q), dtype=torch.long), g, torch.from_numpy(saved))
    errors = {}
    for key, expected in (("t", trace["q_pred"][:, :3]), ("R", wrist_matrix(trace["q_pred"])), ("qc", trace["q_pred"][:, 6:])):
        actual = predicted[key].numpy()
        if key == "qc":
            actual = actual[:, :nj]
        errors[key] = float(np.abs(actual - expected).max())
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    report = {"passed": True, "manipulator": manip, "control_steps": len(q), "saved_intents_match_exactly": True,
              "reencoded_latent_max_error": float(np.abs(z - saved).max()),
              "benchmark_joint_order_equals_kite_action_order": order_ok,
              "benchmark_J1_inference_max_errors": errors, "geometry": meta["fk_check"],
              "success": bool(result["success"][0])}
    (run / "j1_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def check_nh(run, meta, trace, result, spec, saved, z, load_system):
    """NH (docs/newhand_live_proposal.md F3): the offline guard's bank (independent coordinates, mimic parsed) on the hand's adapter
    files (sha256-equal to the files KITE loaded / the adapter's bank used); KITE's full joint vector mapped through the
    adapter's recorded expansion; tolerances as written: t <= 1e-5 m, R <= 1e-4, qc <= 1e-4; coupled children = expansion."""
    import hashlib
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    ex = meta["nh_expand"]; idx = ex["idx"]; full = meta["joint_order"][6:]
    if spec.get("kind") == "leap":  # 2b: the live bank's hand dir = the offline pool's files (hand.json, template.npz)
        same_files = all(sha(Path(spec["hand_dir"]) / f) == sha(Path(ex["hand_dir"]) / f) for f in ("hand.json", "template.npz"))
        if not same_files:
            raise SystemExit(f"offline LEAP files differ from the live ones: {spec['hand_dir']} vs {ex['hand_dir']}")
    else:
        same_files = sha(spec["urdf"]) == sha(meta["urdf"]) and sha(spec["template"]) == sha(ex["bank_template"])
    if not same_files:
        raise SystemExit(f"offline hand files differ from the live ones: {spec['urdf']} / {spec['template']} vs {meta['urdf']} / {ex['bank_template']}")
    bank = build_bank({"surface_sampling": "hand_frame", "robots": [spec]}, torch.device("cpu"))
    coords = list(bank.descs[0].coords); order_ok = coords == [full[i] for i in idx]
    if not order_ok:
        raise SystemExit(f"offline coordinates {coords} do not map onto KITE's joints via the adapter: {[full[i] for i in idx]}")
    nj = len(coords)
    system, _ = load_system("j1", {"kind": "j1", "ckpt": meta["checkpoint"]}, torch.device("cpu"), "hand_frame")
    q = trace["q_before"]; qp = trace["q_pred"]
    qc = torch.zeros(len(q), bank.coord_valid.shape[1]); qc[:, :nj] = torch.from_numpy(q[:, 6:][:, idx])
    g = SimpleNamespace(qc1=qc, R1=torch.from_numpy(wrist_matrix(q)).float(), t1=torch.from_numpy(q[:, :3]))
    with torch.no_grad():
        predicted = system.predict(bank, torch.zeros(len(q), dtype=torch.long), g, torch.from_numpy(saved))
    tol = {"t": 1e-5, "R": 1e-4, "qc": 1e-4}; errors = {}
    for key, expected in (("t", qp[:, :3]), ("R", wrist_matrix(qp)), ("qc", qp[:, 6:][:, idx])):
        actual = predicted[key].numpy()
        if key == "qc":
            actual = actual[:, :nj]
        errors[key] = float(np.abs(actual - expected).max())
    cpl_err = max([float(np.abs(qp[:, 6 + c] - (off + mult * qp[:, 6 + s])).max()) for c, s, mult, off in ex["couplings"]] or [0.0])
    passed = all(errors[k] <= tol[k] for k in tol) and cpl_err <= 1e-6
    report = {"passed": passed, "manipulator": meta["manipulator"], "control_steps": len(q), "saved_intents_match_exactly": True,
              "reencoded_latent_max_error": float(np.abs(z - saved).max()), "offline_files_sha256_equal": same_files,
              "offline_coords_map_onto_kite_joints": order_ok, "tolerances": tol, "benchmark_J1_inference_max_errors": errors,
              "couplings": ex["couplings"], "coupling_expansion_max_error": cpl_err, "geometry": meta["fk_check"],
              "success": bool(result["success"][0])}
    (run / "j1_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit("F3 FAILED")


if __name__ == "__main__":
    main()
