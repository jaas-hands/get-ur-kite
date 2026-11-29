"""Hedging gain g and contacts-only accuracy sz per decoder (evaluation only, 2026-11-29; after Anushka's hedging test).

Model: one call predicts S + g (Z - S), with Z = goal + e_z the decoder's contacts-only estimate. Per pool, system and start
scale k (starts at goal + KITE noise x k, val_start_seed; the same records and starts for every system), with o = t_goal -
t_start (start offset) and d = t_pred - t_start (wrist displacement), both world frame in mm:
  g      = sum(d . o) / sum(o . o)            (pooled over axes and examples)
  sd_res = sqrt(mean |d - g o|^2 / 3)         (per-axis rms of the part of d not explained by the offset; = g * sd(e_z))
  sz     = sd_res / g                         (per-axis contacts-only wrist error)
  g_opt  = s0^2 / (s0^2 + sz^2), s0 = the per-axis start-noise std (5 mm x k): the gain an optimal hedger with that sz picks.
Wrist translation only. KITE's released decoder runs where it has a head (Barrett, Wuji). Writes summary.json.

    PYTHONPATH=src python scripts/decoder/benchmark/hedging_gain.py --out '${GETKITE_RUNS}/hedging_gain_cf3i' --systems a=ckpt ...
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
from transfer_benchmark import HD, WUJI, FrozenPsi, build_bank, load_config, load_pool, load_system, paths, sg_index, sg_to, start_noise  # noqa: E402,E501
from getkite.decoder.kite_reference import build_kite_bank, kite_predict  # noqa: E402
from getkite.decoder.multifamily import fixed_start  # noqa: E402

REPO = Path(paths.REPO)
BASE = "configs/decoder/scratch/c3_psi50k_10x_wrist_leapval105.json"
KINDS = {"joint_contact_get": "j1", "direct_worldaux_v1": "direct_worldaux", "direct_frozentrunk_d1": "direct_worldaux"}


def fit(o, d, s0):
    g = float((d * o).sum() / (o * o).sum())
    sd_res = float(np.sqrt(((d - g * o) ** 2).sum(1).mean() / 3))
    sz = sd_res / g if g > 0 else float("inf")
    return {"g": round(g, 4), "sd_res_mm": round(sd_res, 4), "sz_mm": round(sz, 4), "g_opt": round(s0 ** 2 / (s0 ** 2 + sz ** 2), 4),
            "n": int(len(o))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", nargs="+", required=True, help="name=checkpoint")
    ap.add_argument("--mults", type=float, nargs="+", default=[1.0, 3.0])
    a = ap.parse_args()
    out = Path(paths.expand(a.out)); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(str(REPO / BASE), []); cfg["surface_sampling"] = "hand_frame"
    bank = build_bank({**cfg, "robots": cfg["robots"] + [WUJI]}, dev)
    psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev).eval()
    systems = {}
    for sp in a.systems:
        n, p = sp.split("=", 1); p = paths.expand(p)
        ck = torch.load(p, map_location="cpu", weights_only=False); kind = KINDS[ck["kind"]]; del ck
        systems[n] = load_system(n, {"kind": kind, "ckpt": p}, dev, "hand_frame")[0]
    kite, kmeta = build_kite_bank(cfg["kite_ckpt"], cfg["kite_root"], dev)
    base = start_noise(cfg)
    pools = {"allegro_val": [s for s in cfg["val"] if str(s.get("robot", "")).startswith("allegro")],
             "barrett_val": [s for s in cfg["val"] if s.get("robot") == "barrett"],
             "leap_heldout_105": cfg["extra_eval"]["leap_heldout"],
             "wuji": [{"kind": "kite", "robot": "wujihand_right", "npz": f"{HD}/wujihand_right_eval.npz"}]}
    S = {"_meta": {"mults": a.mults, "base_noise": base, "val_start_seed": cfg["val_start_seed"], "systems": list(systems)}}
    for pn, spec in pools.items():
        if not spec:
            continue
        rec = load_pool(spec, bank).to(dev)
        names = {bank.names[int(i)] for i in torch.unique(rec.r)}
        with torch.no_grad():
            z = torch.cat([psi(rec.c_pos[s:s + 256], rec.c_normal[s:s + 256], rec.c_valid[s:s + 256]) for s in range(0, len(rec), 256)])
        S[pn] = {}
        for m in a.mults:
            sg = sg_to(fixed_start(bank, rec, cfg["val_start_seed"], **{k: v * m for k, v in base.items()}), dev)
            o = ((sg.tg - sg.t1) * 1000).cpu().numpy()
            s0 = base["xyz_std"] * 1000 * m
            runners = dict(systems) | ({"kite_released": None} if names <= set(kmeta["manipulators"]) else {})
            for n, Sy in runners.items():
                with torch.no_grad():
                    if Sy is None:
                        ts = []
                        for s in range(0, len(rec), 256):
                            rb = rec.index(torch.arange(s, min(s + 256, len(rec)), device=dev))
                            ts.append(kite_predict(kite, kmeta, bank, int(rb.r[0]), rb, sg_index(sg, slice(s, s + 256)), dev)[1])
                        t = torch.cat(ts)
                    else:
                        t = torch.cat([Sy.predict(bank, rec.r[s:s + 256], sg_index(sg, slice(s, s + 256)), z[s:s + 256])["t"]
                                       for s in range(0, len(rec), 256)])
                d = ((t - sg.t1) * 1000).cpu().numpy()
                S[pn][f"{n}@x{m:g}"] = fit(o, d, s0)
            print(pn, f"x{m:g}", {n: (S[pn][f'{n}@x{m:g}']['g'], S[pn][f'{n}@x{m:g}']['sz_mm']) for n in runners}, flush=True)
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    print("wrote", out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
