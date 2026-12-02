"""Readout for docs/new_models_eval_plan.md: offline table (Part A) and Barrett closed-loop table with Wilson 95 % intervals and
paired exact McNemar tests (Part B). Writes outputs/new_models/readout.{md,json}.
    python scripts/eval_new_models/readout.py [--out /home/simte/GETyourKITE/outputs/new_models]"""
import argparse
import json
from pathlib import Path

from scipy.stats import binomtest


def proportion_confint(k, n, method="wilson", z=1.959963984540054):
    c = k / n; d = 1 + z * z / n; m = (c + z * z / (2 * n)) / d
    h = z * ((c * (1 - c) / n + z * z / (4 * n * n)) ** 0.5) / d
    return m - h, m + h

ROWS = ["bnew_tail_s0", "bnew_tail_s1", "bnew_tail_s2", "bw1_s0", "bw1_s1", "bw1_s2", "bw1_s3"]
SPLITS = ["test_finger_subset", "test_joint_count", "test_geometry", "test_combined"]


def offline(out, main):
    ref = {f"cf3e_s{i}": main / f"outputs/cf3e_s{i}_kite_code" for i in range(3)}
    rows = {**ref, **{r: out / "offline" / r for r in ROWS}}
    tab = {}
    for name, d in rows.items():
        if not (d / "summary.json").exists():
            continue
        summ = json.loads((d / "summary.json").read_text())
        e = {"sha256_16": summ["checkpoint"]["sha256_16"],
             "val_mm": summ["splits"].get("val", {}).get("model_corr_mm"),
             "val_success": summ["splits"].get("val", {}).get("model_corr_success")}
        for s in SPLITS:
            f = d / f"ours_{s}.json"
            if f.exists():
                m = json.loads(f.read_text())["mean"]
                e[s] = {"mm": m["ours_mm"], "success": m["ours_success"], "own_mm": m["cf3e_corr_mm"], "noop_mm": m["ours_noop_mm"]}
        tab[name] = e
    chk = out / "offline/cf3e_s0_check/summary.json"
    if chk.exists():
        a = json.loads(chk.read_text())["splits"]["val"]["model_corr_mm"]
        b = json.loads((ref["cf3e_s0"] / "summary.json").read_text())["splits"]["val"]["model_corr_mm"]
        tab["_identity_check_cf3e_s0_val_mm"] = {"rerun": a, "dec1": b, "abs_diff": abs(a - b)}
    return tab


def episodes(d):
    res = {}
    for ep in sorted(d.glob("ep*")):
        f = ep / "scores_placing_barrett.json"
        if (ep / "completed.json").exists() and f.exists():
            res[int(ep.name[2:])] = bool(json.loads(f.read_text())["episodes"][0]["success"])
    return res


def mcnemar(a, b):
    eps = sorted(set(a) & set(b))
    n10 = sum(a[e] and not b[e] for e in eps); n01 = sum(b[e] and not a[e] for e in eps)
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return {"episodes": len(eps), "only_a": n10, "only_b": n01, "p_exact": p}


def closed_loop(out, main):
    base = main / "outputs/barrett_mjlab100"
    rows = {"kite": episodes(base / "kite"), "cf3e_s0": episodes(base / "cf3e")}
    for r in ROWS:
        rows[r] = episodes(out / "barrett_mjlab100" / r / "cf3e")
    tab = {}
    for name, e in rows.items():
        k, n = sum(e.values()), len(e)
        lo, hi = proportion_confint(k, n, method="wilson") if n else (None, None)
        tab[name] = {"successes": k, "episodes": n, "wilson95": [lo, hi],
                     "success_episodes": [x for x, v in e.items() if v]}
        if name not in ("kite", "cf3e_s0") and n:
            tab[name]["vs_kite"] = mcnemar(e, rows["kite"])
            tab[name]["vs_cf3e_s0"] = mcnemar(e, rows["cf3e_s0"])
    if rows["bw1_s2"] and rows["bnew_tail_s0"]:
        tab["_bw1_s2_vs_bnew_tail_s0"] = mcnemar(rows["bw1_s2"], rows["bnew_tail_s0"])
    return tab


def md(off, cl):
    L = ["## Part A: offline, kite_code (contact mm / success, our metric; val = predict_j1's metric)", "",
         "| row | sha256[:16] | val | " + " | ".join(s[5:] for s in SPLITS) + " |", "|---" * (3 + len(SPLITS)) + "|"]
    for n, e in off.items():
        if n.startswith("_"):
            continue
        v = f"{e['val_mm']:.2f}" if e.get("val_mm") is not None else "-"
        L.append(f"| {n} | {e['sha256_16']} | {v} | " + " | ".join(
            f"{e[s]['mm']:.2f} / {100*e[s]['success']:.1f} %" if s in e else "-" for s in SPLITS) + " |")
    if "_identity_check_cf3e_s0_val_mm" in off:
        c = off["_identity_check_cf3e_s0_val_mm"]
        L += ["", f"Identity check, CF-3e s0 val rerun: {c['rerun']:.4f} vs {c['dec1']:.4f} mm (diff {c['abs_diff']:.2e})."]
    L += ["", "## Part B: Barrett closed loop, shipped episodes 0-99, 1 call/step, mjlab", "",
          "| row | successes | Wilson 95 % | vs KITE (only row / only KITE, p) | vs CF-3e s0 (only row / only CF-3e, p) |",
          "|---|---|---|---|---|"]
    for n, e in cl.items():
        if n.startswith("_") or not e["episodes"]:
            continue
        w = f"{100*e['wilson95'][0]:.0f}-{100*e['wilson95'][1]:.0f} %"
        f = lambda t: f"{t['only_a']} / {t['only_b']}, p = {t['p_exact']:.2g}" if t else "-"
        L.append(f"| {n} | {e['successes']}/{e['episodes']} | {w} | {f(e.get('vs_kite'))} | {f(e.get('vs_cf3e_s0'))} |")
    if "_bw1_s2_vs_bnew_tail_s0" in cl:
        t = cl["_bw1_s2_vs_bnew_tail_s0"]
        L += ["", f"BW-1 s2 vs B-new + tail s0: only BW-1 {t['only_a']}, only B-new {t['only_b']}, exact p = {t['p_exact']:.3g}."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", type=Path, default=Path("/home/simte/GETyourKITE"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(); a.out = a.out or a.main / "outputs/new_models"
    off, cl = offline(a.out, a.main), closed_loop(a.out, a.main)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "readout.json").write_text(json.dumps({"offline": off, "closed_loop": cl}, indent=1))
    (a.out / "readout.md").write_text(md(off, cl)); print(md(off, cl))
