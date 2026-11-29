"""Decoder load test at the Stage-0 scale (docs/bigdata_proposal.md §0b / Stage 0; 2026-11-28). CPU only.

Bank A = CF-3e's robots (frozen config: LEAP variants, 800 prim, Allegro, Barrett); bank B = A + 800 prim_more + 2,500
prim_x (hand_frame surface sampling, as CF-3e). For each: RobotBank build time and the bytes of its tensors (= its GPU
memory when moved to the GPU, before allocator rounding); training records (CF-3e's train pool; B adds rows 0-25 of the
2,400 prim_x training bodies and of P0900-P1699, as the prim rows in CF-3e); BalancedSampler draw time at CF-3e's batch
(256), mean of N draws after warm-up; the step-time impact against CF-3e's logged examples_per_s. canonical_frame (rule E,
needed at start-up by canonical-frame runs) is timed per body on a sample.
    PYTHONPATH=src python scripts/decoder/primx/load_test.py --out $GETKITE_RUNS/prim_x_stage0/load_test.json
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from getkite.decoder import paths
from getkite.decoder.multifamily import BalancedSampler
from getkite.decoder.robots import canonical_frame, leap_desc
from getkite.decoder.train_scratch import build_bank, load_config, load_pool

DS = Path(os.environ["GETKITE_DATASET"])


def bank_bytes(bank):
    seen, n = set(), 0
    for v in vars(bank).values():
        if torch.is_tensor(v) and id(v) not in seen:
            seen.add(id(v)); n += v.numel() * v.element_size()
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--draws", type=int, default=300)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    run = Path(paths.expand("${GETKITE_RUNS}/cf3e_long_hf"))
    cfg = load_config(str(run / "config.json"), [])
    eps = [json.loads(l).get("examples_per_s") for l in (run / "log.jsonl").read_text().splitlines()[-200:]]
    eps = float(np.median([e for e in eps if e]))
    new_robots = [{"kind": "leap", "hand_dir": str(DS / "prim_more/hands" / f"P{i:04d}")} for i in range(900, 1700)] + \
                 [{"kind": "leap", "hand_dir": str(DS / "prim_x/hands" / f"X{i:04d}")} for i in range(2500)]
    new_train = [{"kind": "leap", "npz": str(DS / "prim_more/examples/kite_code/train" / f"P{i:04d}.npz"), "rows": [0, 25]}
                 for i in range(900, 1700)] + \
                [{"kind": "leap", "npz": str(DS / "prim_x/examples/kite_code/train" / f"X{i:04d}.npz"), "rows": [0, 25]}
                 for i in range(2400)]
    R = {"batch_size": cfg["batch_size"], "cf3e_examples_per_s_median_last200logs": eps,
         "cf3e_step_s": cfg["batch_size"] / eps, "surface_sampling": cfg["surface_sampling"], "banks": {}}
    for name, robots, train in (("A_cf3e", cfg["robots"], cfg["train"]),
                                ("B_cf3e_plus_prim_more_prim_x", cfg["robots"] + new_robots, cfg["train"] + new_train)):
        t0 = time.time()
        bank = build_bank({**cfg, "robots": robots}, "cpu")
        tb = time.time() - t0
        t0 = time.time()
        rec = load_pool(train, bank)
        tr = time.time() - t0
        fam = bank.family
        s = BalancedSampler(rec, fam, seed=0)
        for _ in range(10):
            s.sample(cfg["batch_size"])
        t0 = time.time()
        for _ in range(a.draws):
            s.sample(cfg["batch_size"])
        ts = (time.time() - t0) / a.draws
        fams = {f: len(r) for f, r in zip(s.families, s.robots)}
        R["banks"][name] = {"n_robots": len(bank.names), "families_in_train": fams, "n_train_records": len(rec),
                            "bank_build_s": round(tb, 1), "records_load_s": round(tr, 1),
                            "bank_tensor_MB": bank_bytes(bank) / 2**20, "sampler_ms_per_draw": ts * 1000}
        print(name, json.dumps(R["banks"][name]), flush=True)
        del bank, rec, s
    A, B = R["banks"]["A_cf3e"], R["banks"]["B_cf3e_plus_prim_more_prim_x"]
    extra = (B["sampler_ms_per_draw"] - A["sampler_ms_per_draw"]) / 1000
    R["impact"] = {"extra_sampler_s_per_step": extra, "est_slowdown_frac": extra / R["cf3e_step_s"],
                   "est_steps_per_min_A": 60 / R["cf3e_step_s"], "est_steps_per_min_B": 60 / (R["cf3e_step_s"] + extra),
                   "note": "sampler runs on the CPU between GPU steps (not overlapped in train_joint), so its extra time adds to the "
                           "step; other per-step work is batched over the bank and not expected to scale with the robot count"}
    ids = [DS / "prim_x/hands" / f"X{i:04d}" for i in range(0, 2500, 125)]
    t0 = time.time()
    for d in ids:
        canonical_frame(leap_desc(d))
    cf = (time.time() - t0) / len(ids)
    R["canonical_frame_s_per_body"] = cf
    R["canonical_frame_startup_est_min"] = {"A": cf * A["n_robots"] / 60, "B": cf * B["n_robots"] / 60}
    print(json.dumps(R["impact"]), "canonical_frame s/body", cf, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
