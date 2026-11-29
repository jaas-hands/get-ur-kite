"""Does CF-3e's per-call wrist correction saturate? (evaluation only, 2026-11-29)

Context: in Janice's episode-55 Barrett rollout, CF-3e's per-step wrist command never exceeded 16.1 mm while KITE's reached
24.8 mm, and CF-3e fell 150+ mm behind. Offline check, no simulator: the same records with starts at goal + KITE start noise
x mult, for mult in {0.5, 1, 2, 3, 4, 6, 8}; every system sees the same records and the same starts.

Systems: CF-3e seeds 0-2 (cf3e_long_hf{,_s1,_s2}/best.pt) and KITE's released decoder (only on robots with a released head:
Barrett, Wuji here). Pools: Barrett validation (primary), the 105 held-out LEAP hands and Wuji (reference).

Per example (world frame, base origin): d0 = |t_goal - t_start|, rotation angle start->goal; step = |t_pred - t_start|,
rotation angle start->pred; along = (t_pred - t_start) . unit(t_goal - t_start); remaining = |t_pred - t_goal|; corr_mm.
Mults pooled, binned by d0 (mm) and by the start->goal angle (deg). Writes summary.json, summary.md and per_example.pt.

    PYTHONPATH=src python scripts/decoder/benchmark/step_saturation.py --out '${GETKITE_RUNS}/step_saturation_cf3e'

--systems name=ckpt ... replaces the CF-3e default (2026-11-29 distillation follow-up); a checkpoint that does not exist is
skipped and listed under _meta.skipped. Per system, summary.json records from the checkpoint's own config: distillation
teachers and alpha (or none), start noise, wide-start settings, step.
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
from getkite.decoder.rotations import geodesic_angle  # noqa: E402

REPO = Path(paths.REPO)
MULTS = (0.5, 1, 2, 3, 4, 6, 8)
D_BINS = [0, 5, 10, 15, 20, 30, 45, 70, 100, np.inf]
A_BINS = [0, 5, 10, 20, 40, np.inf]
BASE = "configs/decoder/scratch/c3_psi50k_10x_wrist_leapval105.json"


def stats(x):
    return {"median": round(float(np.median(x)), 3), "p90": round(float(np.quantile(x, 0.9)), 3)} if len(x) else None


def bin_table(per, key_d, bins, unit):
    rows = []
    d = per[key_d]
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (d >= lo) & (d < hi)
        if not s.any():
            continue
        step = per["step_mm" if unit == "mm" else "step_deg"][s]
        row = {"bin": f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">{lo:g}", "n": int(s.sum()),
               "step_median": round(float(np.median(step)), 3), "step_p90": round(float(np.quantile(step, 0.9)), 3),
               "corr_mm_median": round(float(np.median(per["corr_mm"][s])), 3)}
        if unit == "mm":
            row["along_over_d0_median"] = round(float(np.median(per["along_mm"][s] / np.maximum(d[s], 1e-6))), 3)
            row["remaining_mm_median"] = round(float(np.median(per["remaining_mm"][s])), 3)
        else:
            row["remaining_deg_median"] = round(float(np.median(per["remaining_deg"][s])), 3)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mults", type=float, nargs="+", default=list(MULTS))
    ap.add_argument("--systems", nargs="+", default=None, help="name=checkpoint (default: CF-3e seeds 0-2)")
    a = ap.parse_args()
    out = Path(paths.expand(a.out)); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(str(REPO / BASE), [])
    cfg["surface_sampling"] = "hand_frame"
    bank = build_bank({**cfg, "robots": cfg["robots"] + [WUJI]}, dev)
    psi = FrozenPsi(cfg["kite_ckpt"], cfg["kite_root"]).to(dev).eval()
    specs = a.systems or [f"cf3e_s{s}=${{GETKITE_RUNS}}/cf3e_long_hf{'' if s == 0 else f'_s{s}'}/best.pt" for s in range(3)]
    systems, info, skipped = {}, {}, []
    for sp in specs:
        n, ck_path = sp.split("=", 1)
        ck_path = paths.expand(ck_path)
        if not Path(ck_path).exists():
            skipped.append(f"{n}: {ck_path}"); print("skip (missing)", n, ck_path, flush=True); continue
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        kind = {"joint_contact_get": "j1", "direct_worldaux_v1": "direct_worldaux", "direct_frozentrunk_d1": "direct_worldaux"}.get(ck.get("kind"))
        if kind is None or ck.get("config", {}).get("surface_sampling") != "hand_frame":
            skipped.append(f"{n}: kind {ck.get('kind')} / surface {ck.get('config', {}).get('surface_sampling')} not supported"); continue
        c = ck["config"]
        info[n] = {"ckpt": ck_path, "kind": ck["kind"], "step": ck.get("step"), "start": c.get("start"), "start_noise": start_noise(c),
                   "distill_teachers": [Path(t).parent.name for t in c.get("distill_teachers") or []] or None,
                   "distill_alpha": c.get("distill_alpha"), "canonical_frame": bool(c.get("canonical_frame")),
                   **{k: c[k] for k in ("start_wide_mult", "start_wide_frac", "start_wide_teacher") if k in c}}
        del ck
        systems[n] = load_system(n, {"kind": kind, "ckpt": ck_path}, dev, "hand_frame")[0]
        print("loaded", n, info[n], flush=True)
    kite, kmeta = build_kite_bank(cfg["kite_ckpt"], cfg["kite_root"], dev)
    scfg = {"success_pos_mm": POS_MM, "success_normal_deg": ANG_DEG}
    base_noise = start_noise(cfg)
    pools = {"barrett_val": [s for s in cfg["val"] if s.get("robot") == "barrett"],
             "leap_heldout_105": cfg["extra_eval"]["leap_heldout"],
             "wuji": [{"kind": "kite", "robot": "wujihand_right", "npz": f"{HD}/wujihand_right_eval.npz"}]}
    assert len(pools["barrett_val"]) == 1, pools["barrett_val"]
    PE, S = {}, {"_meta": {"mults": a.mults, "base_noise": base_noise, "val_start_seed": cfg["val_start_seed"],
                           "systems": list(systems) + ["kite_released"], "d_bins_mm": D_BINS[:-1], "a_bins_deg": A_BINS[:-1],
                           "kite_heads": list(kmeta["manipulators"]),
                           "skipped": skipped, "system_info": info}}
    for pn, spec in pools.items():
        rec = load_pool(spec, bank).to(dev)
        acc = {}
        for m in a.mults:
            noise = {k: v * m for k, v in base_noise.items()}
            sg = sg_to(fixed_start(bank, rec, cfg["val_start_seed"], **noise), dev)  # same records and starts for every system
            preds = {n: [] for n in systems}
            with torch.no_grad():
                for s in range(0, len(rec), 256):
                    i = slice(s, s + 256)
                    z = psi(rec.c_pos[i], rec.c_normal[i], rec.c_valid[i])
                    for n, Sy in systems.items():
                        preds[n].append(Sy.predict(bank, rec.r[i], sg_index(sg, i), z))
            preds = {n: {k: torch.cat([o[k] for o in v]) for k in ("qc", "R", "t")} for n, v in preds.items()}
            names = {bank.names[int(i)] for i in torch.unique(rec.r)}
            if names <= set(kmeta["manipulators"]):  # KITE's released decoder only where it has a head
                q, t, R = [], [], []
                with torch.no_grad():
                    for s in range(0, len(rec), 256):
                        idx = torch.arange(s, min(s + 256, len(rec)), device=dev)
                        rb = rec.index(idx)
                        assert len(torch.unique(rb.r)) == 1
                        qq, tt, RR = kite_predict(kite, kmeta, bank, int(rb.r[0]), rb, sg_index(sg, slice(s, s + 256)), dev)
                        q.append(qq); t.append(tt); R.append(RR)
                preds["kite_released"] = {"qc": torch.cat(q), "t": torch.cat(t), "R": torch.cat(R)}
            dt = sg.tg - sg.t1
            d0 = dt.norm(dim=-1)
            u = dt / d0.clamp_min(1e-9)[:, None]
            for n, o in preds.items():
                with torch.no_grad():
                    sc = score(bank, rec, rec.r, sg, o["qc"], o["R"], o["t"], scfg)
                per = {"mult": torch.full_like(d0, m), "d0_mm": d0 * 1000,
                       "a0_deg": torch.rad2deg(geodesic_angle(sg.Rg, sg.R1)),
                       "step_mm": (o["t"] - sg.t1).norm(dim=-1) * 1000,
                       "step_deg": torch.rad2deg(geodesic_angle(o["R"], sg.R1)),
                       "along_mm": ((o["t"] - sg.t1) * u).sum(-1) * 1000,
                       "remaining_mm": (o["t"] - sg.tg).norm(dim=-1) * 1000,
                       "remaining_deg": torch.rad2deg(geodesic_angle(o["R"], sg.Rg)),
                       "corr_mm": sc["corr_mm"]}
                for k, v in per.items():
                    acc.setdefault(n, {}).setdefault(k, []).append(v.detach().float().cpu())
        PE[pn] = {n: {k: torch.cat(v) for k, v in d.items()} for n, d in acc.items()}
        S[pn] = {}
        for n, d in PE[pn].items():
            per = {k: v.numpy() for k, v in d.items()}
            S[pn][n] = {"n": int(len(per["d0_mm"])), "max_step_mm": round(float(per["step_mm"].max()), 2),
                        "max_step_deg": round(float(per["step_deg"].max()), 2),
                        "by_d0_mm": bin_table(per, "d0_mm", D_BINS, "mm"), "by_angle_deg": bin_table(per, "a0_deg", A_BINS, "deg"),
                        "by_mult": {f"{m:g}": {"d0_median": round(float(np.median(per["d0_mm"][per["mult"] == m])), 2),
                                               "step_median": round(float(np.median(per["step_mm"][per["mult"] == m])), 2),
                                               "corr_mm_median": round(float(np.median(per["corr_mm"][per["mult"] == m])), 3)}
                                    for m in a.mults}}
        print(pn, {n: S[pn][n]["max_step_mm"] for n in S[pn]}, flush=True)
    torch.save(PE, out / "per_example.pt")
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    lines = ["# Step saturation: CF-3e vs KITE's released decoder (evaluation only)", "",
             f"Starts: goal + KITE start noise x {a.mults}, same records and starts for every system; mults pooled.", ""]
    if skipped:
        lines += ["Skipped (checkpoint missing): " + "; ".join(skipped), ""]
    lines += ["| system | step | distillation | start noise | wide start |", "|---|---|---|---|---|"]
    for n, d in info.items():
        dist = f"{len(d['distill_teachers'])} teachers ({', '.join(d['distill_teachers'])}), alpha {d['distill_alpha']}" \
            if d["distill_teachers"] else "none"
        wide = f"x{d['start_wide_mult']} on {d['start_wide_frac']} ({d['start_wide_teacher']})" if "start_wide_mult" in d else "-"
        lines.append(f"| {n} | {d['step']} | {dist} | {d['start_noise']} | {wide} |")
    lines.append("")
    for pn in pools:
        lines += [f"## {pn}", "", "Compact: median along/d0 per d0 bin (mm); median step (mm) at 45-70 and >100; max step mm / deg", "",
                  "| system | a/d0 0-5 | 5-10 | 15-20 | 20-30 | 45-70 | step 45-70 | step >100 | max step |", "|---|---|---|---|---|---|---|---|---|"]
        for n, d in S[pn].items():
            b = {r["bin"]: r for r in d["by_d0_mm"]}
            g = lambda k, f: b[k][f] if k in b else "-"  # noqa: E731
            lines.append(f"| {n} | " + " | ".join(str(g(k, "along_over_d0_median")) for k in ("0-5", "5-10", "15-20", "20-30", "45-70"))
                         + f" | {g('45-70', 'step_median')} | {g('>100', 'step_median')} | {d['max_step_mm']} / {d['max_step_deg']} |")
        lines.append("")
    for pn in pools:
        lines.append(f"## {pn} (full)")
        for n, d in S[pn].items():
            lines += ["", f"**{n}** (n={d['n']}, max step {d['max_step_mm']} mm / {d['max_step_deg']} deg)", "",
                      "| d0 bin (mm) | n | step median | step p90 | along/d0 median | remaining median (mm) | corr_mm median |",
                      "|---|---|---|---|---|---|---|"]
            lines += [f"| {r['bin']} | {r['n']} | {r['step_median']} | {r['step_p90']} | {r['along_over_d0_median']} | "
                      f"{r['remaining_mm_median']} | {r['corr_mm_median']} |" for r in d["by_d0_mm"]]
            lines += ["", "| angle bin (deg) | n | step median (deg) | step p90 (deg) | remaining median (deg) | corr_mm median |",
                      "|---|---|---|---|---|---|"]
            lines += [f"| {r['bin']} | {r['n']} | {r['step_median']} | {r['step_p90']} | {r['remaining_deg_median']} | "
                      f"{r['corr_mm_median']} |" for r in d["by_angle_deg"]]
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
