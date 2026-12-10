"""RT-CL (docs/rt_cl_plan.md): closed-loop fine-tune of rt1_s0 -> configs/decoder/scratch/rtcl_s0.json.

Base: bw1_hf.json (sha256 2c91f4b4...), which is rt1's recipe without Aryan's KITE-labelled trajectory tuples (rt1's stored
config differs from it only in traj_pool / traj_frac / traj_val, out_dir and defaults). Only the keys below change.

    python scripts/decoder/dlevels/make_rtcl.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "configs/decoder/scratch/bw1_hf.json"
BASE_SHA = "2c91f4b427f12fd416a55df20c65a523cc5590c5726793f52677441b9216a874"

OVERRIDES = {
    "out_dir": "${GETKITE_RUNS}/rtcl_s0",
    "seed": 0,
    "init_ckpt": "${GETKITE_RUNS}/eval/rt1_s0/best.pt",  # rt1_s0 raw weights, 100k (cluster eval file sha256 d6b9eade...)
    "set_config_from": "${GETKITE_RUNS}/rtcl_set_config_stub.pt",  # rt1_s0's stored set_config (config only; weights never read)
    "lr": 1e-4, "contacts_lr": 3.3e-4,  # spec lr 1e-4; contact lr keeps rt1's ratio (1e-3 / 3e-4)
    "warmup_steps": 500, "total_steps": 20000, "snapshot_steps": [10000, 15000, 20000],
    "ema_decay": 0.999,
    # near-grasp starts on half of each batch; the other half keeps rt1's starts (KITE noise, 50 % at x3)
    "near_frac": 0.5, "near_finger_max": 0.5, "near_xyz_m": 0.02, "near_rot_deg": 5.0, "near_mix": [0.4, 0.3, 0.3],
    # unroll exactly those: 4 calls, each fed its own full output (no partial execution, no goal motion), weights 1:2:3:4
    "cl_unroll_k": 4, "cl_on_near": True, "cl_weights": [2.0, 3.0, 4.0],
    "cl_ctrl_pos": [1.0, 1.0], "cl_ctrl_rot": [1.0, 1.0], "cl_ctrl_fingers": [1.0, 1.0], "cl_rot_cap_deg": 180.0,
    "cl_phase_probs": [1.0, 0.0, 0.0],
    # fixed-point term on a quarter of each batch
    "fp_frac": 0.25, "fp_weight": 0.5,
}


def main():
    raw = BASE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BASE_SHA, "bw1_hf.json changed"
    cfg = json.loads(raw)
    cfg.update(OVERRIDES)
    # amendment Dec 9 20:35: monitoring-only eval sets whose files are not on the cluster (no LEAP val split, no
    # multifamily_10x LEAP pool); training, selection and the gate do not use them
    for k in ("leap_heldout", "train_goals_new"):
        cfg["extra_eval"].pop(k)
    cfg["_note"] = ("RT-CL s0 (2026-12-09): closed-loop fine-tune of rt1_s0 per docs/rt_cl_plan.md; base bw1_hf.json "
                    f"(sha256 {BASE_SHA}) = rt1's recipe without the trajectory tuples. Made by scripts/decoder/dlevels/make_rtcl.py.")
    out = ROOT / "configs/decoder/scratch/rtcl_s0.json"
    out.write_text(json.dumps(cfg, indent=1) + "\n")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
