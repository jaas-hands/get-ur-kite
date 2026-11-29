"""Self-restart drift diagnostic (evaluation only, 2026-11-29; after the CF-3h readout and Anushka's suggestions).

Every learned decoder drifts AWAY from a fixed goal when it is called repeatedly from its own prediction near the goal (CF-3h
multicall: e.g. Wuji corr_mm 6.6 -> 9.0 mm over 8 calls; KITE 2.7 -> 2.9), and that drift likely drives the perfect-tracking
ep55 runaway. This separates the candidate causes. From starts at goal + KITE noise x mult (default 1), each system is called
K times (default 8) toward the fixed goal; the start of call k+1 is built from call k's prediction in one of these modes:

  own          the full prediction (wrist + joints), as multicall_check.py;
  wrist_only   the predicted wrist, fingers kept at the ORIGINAL start;
  fingers_only the predicted fingers, wrist kept at the original start;
  random_dist  a synthetic training-style start at the SAME distance from the goal as the prediction, random direction:
               wrist translation |t_pred - t_goal| along a random unit vector, rotation angle(R_pred, R_goal) about a random
               axis, each joint |q_pred - q_goal| with a random sign (clamped to the limits). Drift here but not with `own`
               would mean distance alone isn't it; drift with `own` only means the structure of the model's own errors is.

Inactive joints follow the start as in fixed_start. Every system sees the same records, the same first starts and the same
random draws. Pools: Barrett validation, the 105 held-out LEAP hands, Wuji; KITE's released decoder where it has a head.
Per call: median corr_mm and wrist distance to the goal; drift = call K minus call 1 and call K minus call 4. Writes
summary.json and summary.md.

(CF-3e's canonical frame is fixed per robot from its geometry (robots.canonical_bank), not re-estimated from the start pose,
so frame re-estimation is not a candidate here; D1-bv, which has no canonical frame, is the natural comparison.)

    PYTHONPATH=src python scripts/decoder/benchmark/drift_diagnostic.py --out '${GETKITE_RUNS}/drift_diagnostic' \\
        --systems cf3e_s0='${GETKITE_RUNS}/cf3e_long_hf/best.pt' d1bv_s0='${GETKITE_RUNS}/d1_bv_long_hf/best.pt' ...
"""
from __future__ import annotations

import argparse
import json
import math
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
from getkite.decoder.rotations import axis_angle_matrix, geodesic_angle  # noqa: E402

REPO = Path(paths.REPO)
BASE = "configs/decoder/scratch/c3_psi50k_10x_wrist_leapval105.json"
MODES = ("own", "wrist_only", "fingers_only", "random_dist")
KINDS = {"joint_contact_get": "j1", "direct_worldaux_v1": "direct_worldaux", "direct_frozentrunk_d1": "direct_worldaux"}


def next_start(mode, bank, rec, sg0, sg, o, gen):
    """the start of the next call from this call's prediction o; goal unchanged; inactive joints follow the start."""
    cv = bank.coord_valid[rec.r]
    if mode == "own":
        qc, t, R = o["qc"], o["t"], o["R"]
    elif mode == "wrist_only":
        qc, t, R = sg0.qc1, o["t"], o["R"]
    elif mode == "fingers_only":
        qc, t, R = o["qc"], sg0.t1, sg0.R1
    else:  # random_dist: same distances as the prediction, random directions
        N, dev = o["t"].shape[0], o["t"].device
        rnd = lambda *s: torch.randn(*s, generator=gen).to(dev)  # noqa: E731
        u = rnd(N, 3); u = u / u.norm(dim=-1, keepdim=True)
        t = sg.tg + u * (o["t"] - sg.tg).norm(dim=-1, keepdim=True)
        ax = rnd(N, 3); ax = ax / ax.norm(dim=-1, keepdim=True)
        R = sg.Rg @ axis_angle_matrix(ax, geodesic_angle(o["R"], sg.Rg))
        sign = torch.where(torch.rand(N, o["qc"].shape[1], generator=gen).to(dev) < 0.5, -1.0, 1.0)
        cl, cu = bank.coords_of(rec.r, bank.lower[rec.r]), bank.coords_of(rec.r, bank.upper[rec.r])
        qc = torch.where(cv, torch.minimum(torch.maximum(rec.qc2 + sign * (o["qc"] - rec.qc2).abs(), cl), cu), 0.0)
    qg = torch.where(rec.active & cv, rec.qc2, qc)
    return type(sg)(qc, t, R, qg, sg.tg, sg.Rg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", nargs="+", required=True, help="name=checkpoint")
    ap.add_argument("--mults", type=float, nargs="+", default=[1.0])
    ap.add_argument("--calls", type=int, default=8)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    a = ap.parse_args()
    out = Path(paths.expand(a.out)); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(str(REPO / BASE), []); cfg["surface_sampling"] = "hand_frame"
    bank = build_bank({**cfg, "robots": cfg["robots"] + [WUJI]}, dev)
    psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev).eval()
    systems, info, skipped = {}, {}, []
    for sp in a.systems:
        n, p = sp.split("=", 1); p = paths.expand(p)
        if not Path(p).exists():
            skipped.append(f"{n}: {p}"); continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        kind = KINDS.get(ck.get("kind"))
        if kind is None:
            skipped.append(f"{n}: kind {ck.get('kind')} not supported"); continue
        info[n] = {"kind": ck["kind"], "canonical_frame": bool(ck["config"].get("canonical_frame")), "step": ck.get("step")}
        del ck
        systems[n] = load_system(n, {"kind": kind, "ckpt": p}, dev, "hand_frame")[0]
    kite, kmeta = build_kite_bank(cfg["kite_ckpt"], cfg["kite_root"], dev)
    scfg = {"success_pos_mm": POS_MM, "success_normal_deg": ANG_DEG}
    base = start_noise(cfg)
    pools = {"barrett_val": [s for s in cfg["val"] if s.get("robot") == "barrett"],
             "leap_heldout_105": cfg["extra_eval"]["leap_heldout"],
             "wuji": [{"kind": "kite", "robot": "wujihand_right", "npz": f"{HD}/wujihand_right_eval.npz"}]}
    S = {"_meta": {"mults": a.mults, "calls": a.calls, "modes": a.modes, "skipped": skipped, "system_info": info,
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
            for mode in a.modes:
                for n, Sy in runners.items():
                    gen = torch.Generator().manual_seed(1234)  # same random draws for every system (random_dist)
                    sg, corr, wrist = sg0, [], []
                    for _ in range(a.calls):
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
                                o = {k: torch.cat([x[k] for x in parts]) for k in ("qc", "R", "t")}
                            sc = score(bank, rec, rec.r, sg0, o["qc"], o["R"], o["t"], scfg)
                        corr.append(float(np.median(sc["corr_mm"].float().cpu().numpy())))
                        wrist.append(float(np.median(((o["t"] - sg0.tg).norm(dim=-1) * 1000).cpu().numpy())))
                        sg = next_start(mode, bank, rec, sg0, sg, o, gen)
                    k4 = min(3, len(corr) - 1)
                    S[pn][f"{n}@x{m:g}/{mode}"] = {"corr_mm_median": [round(x, 3) for x in corr],
                                                    "wrist_mm_median": [round(x, 3) for x in wrist],
                                                    "drift_corr_1_to_K": round(corr[-1] - corr[0], 3),
                                                    "drift_corr_4_to_K": round(corr[-1] - corr[k4], 3),
                                                    "drift_wrist_1_to_K": round(wrist[-1] - wrist[0], 3)}
                    print(pn, mode, n, f"x{m:g}", [round(x, 2) for x in corr], flush=True)
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    L = ["# Self-restart drift diagnostic (evaluation only)", "",
         f"Starts at KITE noise x {a.mults}; {a.calls} calls toward a fixed goal; restart modes {a.modes}.", ""]
    for pn in pools:
        L += [f"## {pn}", "", "| system @ mult / mode | corr_mm call 1 / 4 / K | drift corr 1->K | drift corr 4->K | wrist mm call 1 / K | drift wrist 1->K |",
              "|---|---|---|---|---|---|"]
        for n, d in S[pn].items():
            c, w = d["corr_mm_median"], d["wrist_mm_median"]
            L.append(f"| {n} | {c[0]} / {c[min(3, len(c) - 1)]} / {c[-1]} | {d['drift_corr_1_to_K']} | {d['drift_corr_4_to_K']} | "
                     f"{w[0]} / {w[-1]} | {d['drift_wrist_1_to_K']} |")
        L.append("")
    (out / "summary.md").write_text("\n".join(L))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
