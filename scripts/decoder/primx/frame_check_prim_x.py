"""Rule-E frame check on prim_x / prim_more (Stage 0 hard-stop criterion, docs/bigdata_proposal.md §4; 2026-11-28).

Per body: angle between its rule-E canonical frame (robots.canonical_frame, from description + template only) and its
native palm frame, angle_deg(Q) exactly as frame_robustness_eval.py / misframed_training_eval.py. Bands: > 30 deg
(mis-framed), 15-30 deg, < 15 deg. Stop criterion (fixed before running): prim_x > 30 deg rate > 2x the old rate
(old: P0000-P0799).
    PYTHONPATH=src python scripts/decoder/primx/frame_check_prim_x.py --out $GETKITE_RUNS/prim_x_stage0/frame_check.json
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DS = Path(os.environ["GETKITE_DATASET"])
SETS = {
    "old_train_P0000_P0799": (DS / "prim/hands", [f"P{i:04d}" for i in range(800)]),
    "old_heldout_P0800_P0899": (DS / "prim/hands", [f"P{i:04d}" for i in range(800, 900)]),
    "prim_more_P0900_P1699": (DS / "prim_more/hands", [f"P{i:04d}" for i in range(900, 1700)]),
    "prim_x_train_X0000_X2399": (DS / "prim_x/hands", [f"X{i:04d}" for i in range(2400)]),
    "prim_x_heldout_X2400_X2499": (DS / "prim_x/hands", [f"X{i:04d}" for i in range(2400, 2500)]),
}


def angle_deg(R):  # = frame_robustness_eval.angle_deg
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def one(hd):
    import torch
    torch.set_num_threads(1)
    from getkite.decoder.robots import canonical_frame, leap_desc
    Q, _ = canonical_frame(leap_desc(hd))
    return angle_deg(Q)


def summ(a):
    a = np.asarray(a)
    n = len(a)
    return {"n": n, "gt30": int((a > 30).sum()), "gt30_rate": float((a > 30).mean()),
            "band15_30": int(((a >= 15) & (a <= 30)).sum()), "band15_30_rate": float(((a >= 15) & (a <= 30)).mean()),
            "lt15_rate": float((a < 15).mean()), "median_deg": float(np.median(a)), "p90_deg": float(np.percentile(a, 90)),
            "max_deg": float(a.max())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8))); a = ap.parse_args()
    R = {"definition": __doc__.split("\n\n")[1].strip(), "sets": {}, "angles": {}}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, (root, ids) in SETS.items():
            ids = [i for i in ids if (root / i / "hand.json").exists()]
            ang = list(ex.map(one, [str(root / i) for i in ids], chunksize=8))
            R["angles"][name] = dict(zip(ids, ang))
            R["sets"][name] = summ(ang)
            print(name, json.dumps(R["sets"][name]), flush=True)
    old = R["sets"]["old_train_P0000_P0799"]["gt30_rate"]
    xa = list(R["angles"]["prim_x_train_X0000_X2399"].values()) + list(R["angles"]["prim_x_heldout_X2400_X2499"].values())
    R["sets"]["prim_x_all_X0000_X2499"] = sx = summ(xa)
    R["stop_rule"] = {"old_gt30_rate": old, "threshold_gt30_rate": 2 * old, "prim_x_gt30_rate": sx["gt30_rate"],
                      "ratio_vs_old": sx["gt30_rate"] / old if old else None, "stop": bool(sx["gt30_rate"] > 2 * old)}
    print(json.dumps(R["stop_rule"]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
