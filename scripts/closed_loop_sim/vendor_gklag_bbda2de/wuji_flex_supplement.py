"""SUPPLEMENT to divergence_fresh.py --hand wuji (evaluation only; not one of the vendored readouts).

Why: the wujihand start pose (wuji_start_pose_12) has the fingers partly flexed and the hand opens on approach, so
flex_max_deg over the whole episode is the start pose for most runs, and the Barrett "close" rule (mean flexion
+5 deg over its value at touch) is rarely met when averaged over the 14 Wuji flexion joints. Here, from first touch on:
  flex_gain_after_touch  max over t >= touch of mean flexion(t) - mean flexion(touch)   (deg)
  flex_max_after_touch   max over t >= touch of mean flexion                             (deg)
  close3_after_touch     first step after touch where mean flexion >= value at touch + 3 deg, minus touch
Same FLEX joints as divergence_fresh.py (fingers 2-5 joints 1,3,4 + thumb joints 3,4). Touch = first step with
hand-object contact (execution_trace), as in divergence_fresh.py (no fallback needed: every Wuji run touches).

    python wuji_flex_supplement.py --run LINKDIR --kite LINKDIR --out OUT.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

FLEX = [10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 8, 9]


def per(epd):
    q = np.load(epd / "rollout_trace.npz")["low_level_q_input_world"].astype(np.float64)
    c = np.load(epd / "execution_trace.npz")["object_contacts_at_step_end"]
    sc = json.loads((epd / "scores_placing_wuji.json").read_text())["episodes"][0]
    fl = np.rad2deg(q[:, FLEX].mean(1))
    if not (c > 0).any():
        return {"success": bool(sc["success"]), "touch": None}
    t = int(np.argmax(c > 0)); up = np.flatnonzero(fl[t:] >= fl[t] + 3.0)
    return {"success": bool(sc["success"]), "touch": t, "flex_gain_after_touch": float(fl[t:].max() - fl[t]),
            "flex_max_after_touch": float(fl[t:].max()), "close3_after_touch": int(up[0]) if len(up) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True); ap.add_argument("--kite", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for epd in sorted(a.run.glob("ep[0-9][0-9]")):
        r, k = per(epd), per(a.kite / epd.name)
        rows.append({"ep": int(epd.name[2:]), **r, **{f"kite_{x}": v for x, v in k.items()}})
    keys = ["flex_gain_after_touch", "flex_max_after_touch", "close3_after_touch"]
    out = {"doc": __doc__.split("\n")[0], "n": len(rows), "close3_never": {}}
    for sub, sel in (("all", rows), ("kite_solved", [r for r in rows if r["kite_success"]])):
        ok, fail = [r for r in sel if r["success"]], [r for r in sel if not r["success"]]
        blk = {"n_ok": len(ok), "n_fail": len(fail)}
        for k in keys:
            vo, vf = [r[k] for r in ok if r.get(k) is not None], [r[k] for r in fail if r.get(k) is not None]
            blk[k] = {"median_ok": float(np.median(vo)) if vo else None, "median_fail": float(np.median(vf)) if vf else None,
                      "auc_fail_higher": (round(float(mannwhitneyu(vf, vo).statistic / (len(vf) * len(vo))), 3) if len(vf) >= 3 and len(vo) >= 3 else None),
                      "p": (round(float(mannwhitneyu(vf, vo).pvalue), 4) if len(vf) >= 3 and len(vo) >= 3 else None),
                      "n_fail": len(vf), "n_ok": len(vo)}
        blk["close3_never_share"] = {"ok": round(np.mean([r.get("close3_after_touch") is None for r in ok]), 3) if ok else None,
                                     "fail": round(np.mean([r.get("close3_after_touch") is None for r in fail]), 3) if fail else None}
        out[sub] = blk
    out["kite_reference_medians"] = {k: float(np.median([r[f"kite_{k}"] for r in rows if r.get(f"kite_{k}") is not None])) for k in keys}
    out["kite_close3_never_share"] = round(np.mean([r.get("kite_close3_after_touch") is None for r in rows]), 3)
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps({"summary": out, "episodes": rows}, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
