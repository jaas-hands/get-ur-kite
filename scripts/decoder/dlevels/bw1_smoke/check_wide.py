"""BW-1 smoke (b): wide starts as train_joint draws them (the same draw_start / mixing code path, same generator use) on the
BW-1 training pool. Checks: (1) no teachers in the config, so every motion target is target_residuals(start, goal) (ground
truth), for wide and near examples alike; (2) wide fraction over 200 batches of 256 about 0.5; (3) wide start offsets (t1 - t2,
geodesic start-goal angle (mean, rad), joint q1 - q2 / range, unclamped interior) have std (angle: mean) x3 those of near starts; joints are reported, not gated (limits clamp the wide draws) (KITE: 5 mm, 5 deg, 5 %).
Usage: python check_wide.py <bw1 config.json>"""
import json, math, sys
import numpy as np, torch
from getkite.decoder.multifamily import BalancedSampler, draw_start
from getkite.decoder.train_joint import J1_DEFAULTS
from getkite.decoder.train_scratch import build_bank, load_config, load_pool, start_noise

cfg = J1_DEFAULTS | load_config(sys.argv[1], [])
assert not cfg.get("distill_teachers"), "BW-1 must have no teachers"
assert cfg["start_wide_frac"] == 0.5 and cfg["start_wide_scale"] == 3.0
bank = build_bank(cfg, torch.device("cpu")); train = load_pool(cfg["train"], bank)
noise = start_noise(cfg); sampler = BalancedSampler(train, bank.family, seed=cfg["seed"])
sgen = torch.Generator().manual_seed(cfg["seed"] + 1000)
fr, off = [], {"near": {"t": [], "e": [], "q": []}, "wide": {"t": [], "e": [], "q": []}}
for _ in range(200):
    rb = train.index(sampler.sample(cfg["batch_size"]))
    sg = draw_start(bank, rb, sgen, **noise)                                         # exactly as train_joint.main
    sgw = draw_start(bank, rb, sgen, **{k: v * cfg["start_wide_scale"] for k, v in noise.items()})
    wide = torch.rand(len(rb.r), generator=sgen) < cfg["start_wide_frac"]
    sg = type(sg)(**{f: torch.where(wide.view(-1, *([1] * (getattr(sg, f).dim() - 1))), getattr(sgw, f), getattr(sg, f))
                     for f in sg.__dataclass_fields__})
    fr.append(float(wide.float().mean()))
    cl, cu = bank.coords_of(rb.r, bank.lower[rb.r]), bank.coords_of(rb.r, bank.upper[rb.r])
    rng = (cu - cl).clamp_min(1e-9); q = (sg.qc1 - rb.qc2) / rng
    inside = bank.coord_valid[rb.r] & (sg.qc1 > cl + 1e-6) & (sg.qc1 < cu - 1e-6)  # unclamped joints only
    Rr = rb.R2.transpose(-1, -2) @ sg.R1                        # start relative to goal orientation
    de = torch.acos(((Rr.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))  # geodesic angle (rad)
    for name, m in (("near", ~wide), ("wide", wide)):
        off[name]["t"].append((sg.t1 - rb.t2)[m]); off[name]["e"].append(de[m]); off[name]["q"].append(q[m][inside[m]])
st = {n: {k: float(torch.cat(v).std()) if k != "e" else float(torch.cat(v).mean()) for k, v in d.items()} for n, d in off.items()}
ratio = {k: st["wide"][k] / st["near"][k] for k in ("t", "e", "q")}
res = {"wide_frac_mean": float(np.mean(fr)), "wide_frac_min_max": [min(fr), max(fr)],
       "near_std": {"t_mm": st["near"]["t"] * 1e3, "angle_mean_deg": math.degrees(st["near"]["e"]), "q_frac": st["near"]["q"]},
       "wide_std": {"t_mm": st["wide"]["t"] * 1e3, "angle_mean_deg": math.degrees(st["wide"]["e"]), "q_frac": st["wide"]["q"]},
       "wide_over_near": ratio, "targets": "ground truth for all examples (no distill_teachers; train_joint computes the motion "
       "loss only against target_residuals(start, goal) when teachers is None)"}
res["pass"] = bool(abs(res["wide_frac_mean"] - 0.5) < 0.01 and abs(ratio["t"] - 3) < 0.15 and abs(ratio["e"] - 3) < 0.15)
print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 1)
