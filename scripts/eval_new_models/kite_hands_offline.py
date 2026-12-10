"""docs/kite_hands_offline_plan.md: GET rows vs KITE's released decoder on KITE's own hands (Barrett, Allegro, Wuji).
Protocol of new_family_eval.py / the team's transfer benchmark (fixed_start with val_start_seed, KITE start noise x1, frozen
psi, transfer_benchmark.score); the KITE row runs each hand's released head through KITE's predict_action
(kite_reference.kite_predict) on the same records and starts. Only Allegro, Barrett and Wuji go into the bank; the identity
gate (old pools reproduce the recorded KITE and CF-3e numbers) guards that this does not change the result.

    PYTHONPATH=src python scripts/eval_new_models/kite_hands_offline.py --out OUT.json \
        --pool allegro_right=A.npz --pool barrett=B.npz --pool wujihand_right=W.npz [--rows ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/decoder/benchmark")); sys.path.insert(0, str(REPO / "scripts/decoder/diagnostics"))
from crossbody_heldout_eval import ANG_DEG, POS_MM, WUJI, sg_index, sg_to  # noqa: E402
from transfer_benchmark import load_system, score  # noqa: E402
from wuji_per_example import paired_boot  # noqa: E402
from getkite.decoder import paths  # noqa: E402
from getkite.decoder.kite_reference import build_kite_bank, kite_predict  # noqa: E402
from getkite.decoder.multifamily import fixed_start  # noqa: E402
from getkite.decoder.train_scratch import FrozenPsi, build_bank, load_config, load_pool, start_noise  # noqa: E402

ROWS = {"cf3e_s0": "cf3e_long_hf", "bnew_tail_s1": "eval/bnew_tail_s1", "bw1_s2": "eval/bw1_s2", "rt1_s0": "eval/rt1_s0"}
METRICS = ("corr_mm", "corr_success", "compat_success", "wrist_mm", "wrist_deg")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wilson_like(x):
    """mean with a 95 % bootstrap interval over records (same resampling as paired_boot)."""
    g = np.random.default_rng(0)
    x = np.asarray(x, dtype=np.float64)
    m = x[g.integers(0, len(x), (4000, len(x)))].mean(1)
    return {"mean": round(float(x.mean()), 4), "ci95": [round(float(np.quantile(m, .025)), 4), round(float(np.quantile(m, .975)), 4)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", action="append", required=True, help="robot=npz (robot in allegro_right, barrett, wujihand_right)")
    ap.add_argument("--rows", nargs="+", default=list(ROWS))
    ap.add_argument("--plan", default="docs/kite_hands_offline_plan.md")
    a = ap.parse_args()
    B = json.loads((REPO / "configs/decoder/benchmark/transfer_v1_leapval105.json").read_text())
    dev = torch.device("cuda")
    cfg = load_config(str(REPO / B["base_config"]), []); cfg["surface_sampling"] = B["surface_sampling"]
    torch.manual_seed(0); noise = start_noise(cfg)
    kite_robots = [r for r in cfg["robots"] if r.get("robot") in ("allegro_right", "barrett")]
    assert len(kite_robots) == 2, kite_robots
    bank = build_bank({**cfg, "robots": kite_robots + [WUJI]}, dev)
    psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev).eval()
    ck = {n: paths.expand(f"${{GETKITE_RUNS}}/{ROWS[n]}/best.pt") for n in a.rows}
    sysm = {n: load_system(n, {"kind": "j1", "ckpt": c}, dev, B["surface_sampling"])[0] for n, c in ck.items()}
    kmodel, kmeta = build_kite_bank(cfg["kite_ckpt"], cfg["kite_root"], dev)
    scfg = {"success_pos_mm": POS_MM, "success_normal_deg": ANG_DEG}
    pools = dict(p.split("=", 1) for p in a.pool)
    R = {"plan": a.plan, "rows": {n: {"run_dir": ROWS[n], "sha256": sha(ck[n])} for n in a.rows},
         "kite_released": {"ckpt": cfg["kite_ckpt"], "sha256_16": sha(paths.expand(cfg["kite_ckpt"]))[:16]},
         "pool_files": {r: {"npz": f, "sha256": sha(f)} for r, f in pools.items()},
         "start": {"val_start_seed": cfg["val_start_seed"], "noise_x1": noise}, "results": {}}
    for robot, f in pools.items():
        rec = load_pool([{"kind": "kite", "robot": robot, "npz": f}], bank).to(dev)
        ri = bank.names.index(robot)
        assert bool((rec.r == ri).all())
        with torch.no_grad():
            z = torch.cat([psi(rec.c_pos[s:s + 256], rec.c_normal[s:s + 256], rec.c_valid[s:s + 256]) for s in range(0, len(rec), 256)])
        sg = sg_to(fixed_start(bank, rec, cfg["val_start_seed"], **noise), dev)
        per = {}
        with torch.no_grad():
            per["no_movement"] = score(bank, rec, rec.r, sg, sg.qc1, sg.R1, sg.t1, scfg)
            o = [kite_predict(kmodel, kmeta, bank, ri, rec.index(torch.arange(b, min(b + 256, len(rec)), device=dev)),
                              sg_index(sg, slice(b, b + 256)), dev) for b in range(0, len(rec), 256)]
            qc, t, Rm = (torch.cat([x[i] for x in o]) for i in range(3))
            per["kite_released"] = score(bank, rec, rec.r, sg, qc, Rm, t, scfg)
            for n, S in sysm.items():
                o = [S.predict(bank, rec.r[b:b + 256], sg_index(sg, slice(b, b + 256)), z[b:b + 256]) for b in range(0, len(rec), 256)]
                o = {k: torch.cat([x[k] for x in o]) for k in ("qc", "R", "t")}
                per[n] = score(bank, rec, rec.r, sg, o["qc"], o["R"], o["t"], scfg)
        per = {n: {k: v.float().cpu().numpy() for k, v in d.items()} for n, d in per.items()}
        F = {"n": len(rec)}
        for n, p in per.items():
            F[n] = {k: wilson_like(p[k]) for k in METRICS if k in p}
            if n not in ("no_movement", "kite_released"):
                F[n]["minus_kite_released"] = {k: paired_boot(p[k], per["kite_released"][k]) for k in ("corr_mm", "wrist_mm")}
        R["results"][robot] = F
        print(robot, len(rec), {n: F[n]["corr_mm"]["mean"] for n in per}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(R, indent=1)); print("wrote", a.out)


if __name__ == "__main__":
    main()
