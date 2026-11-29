"""Repeated decoder calls toward a fixed goal (evaluation only; docs/cf3h_tail_finetune.md, reported, not gating; added
2026-11-29 at Anushka's suggestion, before any CF-3h result).

A higher gain per call could overshoot or oscillate in closed loop. Offline check: from starts at goal + KITE start noise x
mult (default 1 and 3), call each decoder K times (default 8), each call starting from the previous call's predicted pose
(wrist and joints; inactive joints follow the new start, as fixed_start), the goal and request fixed. Every system sees the
same records and the same first starts. Pools: Barrett validation, the 105 held-out LEAP hands, Wuji; KITE's released decoder
where it has a head (Barrett, Wuji).

Per call k = 1..K, per system, pool and mult: median and p90 of corr_mm and of the wrist distance to the goal; the fraction of
examples that overshoot (the call moves past the goal along the start->goal direction by > 2 mm); and the change in median
corr_mm from call 4 to call K (drift). Writes summary.json and summary.md.

    PYTHONPATH=src python scripts/decoder/benchmark/multicall_check.py --out '${GETKITE_RUNS}/multicall_cf3h' \\
        --systems cf3e_s0='${GETKITE_RUNS}/cf3e_long_hf/best.pt' ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transfer_benchmark import (ANG_DEG, HD, POS_MM, WUJI, FrozenPsi, build_bank, load_config, load_pool,  # noqa: E402
                                load_system, paths, score, sg_index, sg_to, start_noise)
from getkite.decoder.kite_reference import build_kite_bank, kite_predict  # noqa: E402
from getkite.decoder.multifamily import fixed_start  # noqa: E402

REPO = Path(paths.REPO)
BASE = "configs/decoder/scratch/c3_psi50k_10x_wrist_leapval105.json"
OVERSHOOT_MM = 2.0


def restart(bank, rec, sg, o):
    """the next call's start = this call's prediction; goal unchanged; inactive joints follow the start (as fixed_start)."""
    cv = bank.coord_valid[rec.r]
    qg = torch.where(rec.active & cv, rec.qc2, o["qc"])
    return type(sg)(o["qc"], o["t"], o["R"], qg, sg.tg, sg.Rg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", nargs="+", required=True, help="name=checkpoint")
    ap.add_argument("--mults", type=float, nargs="+", default=[1.0, 3.0])
    ap.add_argument("--calls", type=int, default=8)
    a = ap.parse_args()
    out = Path(paths.expand(a.out)); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(str(REPO / BASE), []); cfg["surface_sampling"] = "hand_frame"
    bank = build_bank({**cfg, "robots": cfg["robots"] + [WUJI]}, dev)
    psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev).eval()
    systems, skipped = {}, []
    for sp in a.systems:
        n, p = sp.split("=", 1); p = paths.expand(p)
        if not Path(p).exists():
            skipped.append(f"{n}: {p}"); continue
        systems[n] = load_system(n, {"kind": "j1", "ckpt": p}, dev, "hand_frame")[0]
    kite, kmeta = build_kite_bank(cfg["kite_ckpt"], cfg["kite_root"], dev)
    scfg = {"success_pos_mm": POS_MM, "success_normal_deg": ANG_DEG}
    base = start_noise(cfg)
    pools = {"barrett_val": [s for s in cfg["val"] if s.get("robot") == "barrett"],
             "leap_heldout_105": cfg["extra_eval"]["leap_heldout"],
             "wuji": [{"kind": "kite", "robot": "wujihand_right", "npz": f"{HD}/wujihand_right_eval.npz"}]}
    S = {"_meta": {"mults": a.mults, "calls": a.calls, "overshoot_mm": OVERSHOOT_MM, "skipped": skipped,
                   "val_start_seed": cfg["val_start_seed"]}}
    for pn, spec in pools.items():
        rec = load_pool(spec, bank).to(dev)
        names = {bank.names[int(i)] for i in torch.unique(rec.r)}
        use_kite = names <= set(kmeta["manipulators"])
        with torch.no_grad():
            z = torch.cat([psi(rec.c_pos[s:s + 256], rec.c_normal[s:s + 256], rec.c_valid[s:s + 256]) for s in range(0, len(rec), 256)])
        S[pn] = {}
        for m in a.mults:
            sg0 = sg_to(fixed_start(bank, rec, cfg["val_start_seed"], **{k: v * m for k, v in base.items()}), dev)
            runners = dict(systems) | ({"kite_released": None} if use_kite else {})
            for n, Sy in runners.items():
                sg, rows, corr = sg0, [], []
                for k in range(1, a.calls + 1):
                    with torch.no_grad():
                        if Sy is None:
                            q, t, R = [], [], []
                            for s in range(0, len(rec), 256):
                                rb = rec.index(torch.arange(s, min(s + 256, len(rec)), device=dev))
                                qq, tt, RR = kite_predict(kite, kmeta, bank, int(rb.r[0]), rb, sg_index(sg, slice(s, s + 256)), dev)
                                q.append(qq); t.append(tt); R.append(RR)
                            o = {"qc": torch.cat(q), "t": torch.cat(t), "R": torch.cat(R)}
                        else:
                            parts = [Sy.predict(bank, rec.r[s:s + 256], sg_index(sg, slice(s, s + 256)), z[s:s + 256])
                                     for s in range(0, len(rec), 256)]
                            o = {key: torch.cat([x[key] for x in parts]) for key in ("qc", "R", "t")}
                        sc = score(bank, rec, rec.r, sg0, o["qc"], o["R"], o["t"], scfg)
                    dt = sg.tg - sg.t1
                    d = dt.norm(dim=-1)
                    along = ((o["t"] - sg.t1) * (dt / d.clamp_min(1e-9)[:, None])).sum(-1)
                    over = ((along - d) * 1000 > OVERSHOOT_MM).float().mean()
                    c = sc["corr_mm"].float().cpu().numpy(); w = ((o["t"] - sg.tg).norm(dim=-1) * 1000).cpu().numpy()
                    corr.append(float(np.median(c)))
                    rows.append({"call": k, "corr_mm_median": round(float(np.median(c)), 3), "corr_mm_p90": round(float(np.quantile(c, 0.9)), 3),
                                 "wrist_mm_median": round(float(np.median(w)), 3), "wrist_mm_p90": round(float(np.quantile(w, 0.9)), 3),
                                 "overshoot_frac": round(float(over), 4)})
                    sg = restart(bank, rec, sg, o)
                S[pn][f"{n}@x{m:g}"] = {"calls": rows, "drift_corr_mm_4_to_last": round(corr[-1] - corr[min(3, len(corr) - 1)], 3)}
                print(pn, n, f"x{m:g}", [r["corr_mm_median"] for r in rows], flush=True)
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    L = ["# Repeated calls toward a fixed goal (evaluation only)", "",
         f"Starts at KITE noise x {a.mults}; {a.calls} calls, each from the previous prediction; overshoot = past the goal by > "
         f"{OVERSHOOT_MM} mm along the start->goal direction.", ""]
    for pn in pools:
        L += [f"## {pn}", "", "| system @ mult | corr_mm median per call 1..K | wrist_mm median call 1 / K | overshoot call 1 / K | drift 4->K |",
              "|---|---|---|---|---|"]
        for n, d in S[pn].items():
            r = d["calls"]
            L.append(f"| {n} | {' / '.join(str(x['corr_mm_median']) for x in r)} | {r[0]['wrist_mm_median']} / {r[-1]['wrist_mm_median']} | "
                     f"{r[0]['overshoot_frac']} / {r[-1]['overshoot_frac']} | {d['drift_corr_mm_4_to_last']} |")
        L.append("")
    (out / "summary.md").write_text("\n".join(L))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
