"""Summarise live-sim placing runs: success (Wilson 95 %), staged score, contact lag, per object, paired McNemar,
decoder time and failure stages.

    python scripts/closed_loop_sim/summarize_runs.py --runs runs.csv --stages stages.csv --out summary.md \
        [--pair "hand|sysA|callsA|sysB|callsB" ...]

runs.csv / stages.csv: as failure_stages.py (its --runs input and --out output). A group is (hand, system, calls).
Lag = contact_before_mm over control steps 5-35 (Janice's analyze_oracle_trace metric; contact_lag.py):
  cb mean = mean of per-run means; cb max = max of per-run maxima; frac>=40 = fraction of runs ever >= 40 mm there.
Paired exact McNemar (two-sided, binomial): n10 = A succeeded and B failed, n01 = the reverse, on the episodes both
groups have. Runs that crashed (no score file or failure_stages error) are listed, never dropped silently.
Decoder ms per control step: from j1_step_ms.npy where the run has it (our adapter), else "-".
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

STAGES = ("approach", "contact", "grasp", "lift", "carry", "success")


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def lag(lag_csv, decoder=""):
    rows = list(csv.DictReader(open(lag_csv)))
    if rows and "decoder" in rows[0]:
        rows = [r for r in rows if r["decoder"] == decoder]
    cb = np.array([float(r["contact_before_mm"]) for r in rows])[5:36]
    return float(cb.mean()), float(cb.max()), bool((cb >= 40).any())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--stages", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="Live-sim Objects Placing")
    ap.add_argument("--pair", action="append", default=[])
    a = ap.parse_args()
    runs = list(csv.DictReader(open(a.runs)))
    stages = {(r["system"], r["calls"], r["hand"], r["episode"]): r for r in csv.DictReader(open(a.stages))}
    G = defaultdict(dict); crashed = []
    for r in runs:
        key = (r["hand"], r["system"], r["calls"]); ep = int(r["episode"]); run = Path(r["run"])
        st = stages.get((r["system"], r["calls"], r["hand"], r["episode"]), {})
        sf = list(run.glob("scores_placing_*.json"))
        if not sf or st.get("error"):
            crashed.append(f"{key} ep{ep}: {st.get('error') or 'no score file'}"); continue
        d = json.loads(sf[0].read_text())
        if d.get("exit_code", 0) != 0:
            crashed.append(f"{key} ep{ep}: exit_code {d.get('exit_code')}"); continue
        e = d["episodes"][0]
        cbm, cbx, f40 = lag(r.get("lag_csv") or run / "lag" / "per_step.csv", r.get("lag_decoder") or "")
        ms = np.load(run / "j1_step_ms.npy") if (run / "j1_step_ms.npy").exists() else None
        G[key][ep] = dict(success=int(bool(e["success"])), score=float(e["score"]), object=e["object_id"], cb_mean=cbm,
                          cb_max=cbx, f40=f40, ms=ms, **{k: st.get(k, "") for k in (
                              "stage_reached", "failed_at", "max_wrist_step_mm", "max_wrist_step_deg", "first_cb_ge40",
                              "ref_kind", "wrist_err_mm", "wrist_err_deg")})
    objs = sorted({v["object"] for g in G.values() for v in g.values()})
    md = [f"# {a.title}", "", __doc__.split("\n\n")[2].strip(), ""]
    md += ["| hand | system | calls | n | success | Wilson 95% | mean score | median score | cb mean | cb max | frac>=40 | "
           "decoder ms/step (mean) | " + " | ".join(objs) + " |", "|---" * (12 + len(objs)) + "|"]
    for key in sorted(G):
        g = G[key]; n = len(g); k = sum(v["success"] for v in g.values()); lo, hi = wilson(k, n)
        sc = np.array([v["score"] for v in g.values()])
        ms = [v["ms"] for v in g.values() if v["ms"] is not None]
        mss = f"{np.mean(np.concatenate(ms)):.1f}" if ms else "-"
        per = " | ".join(f"{sum(v['success'] for v in g.values() if v['object'] == o)}/{sum(1 for v in g.values() if v['object'] == o)}" for o in objs)
        md.append(f"| {key[0]} | {key[1]} | {key[2]} | {n} | {k}/{n} ({100*k/n:.1f}%) | [{100*lo:.1f}, {100*hi:.1f}]% | "
                  f"{100*sc.mean():.1f}% | {100*np.median(sc):.1f}% | {np.mean([v['cb_mean'] for v in g.values()]):.1f} | "
                  f"{max(v['cb_max'] for v in g.values()):.1f} | {np.mean([v['f40'] for v in g.values()]):.2f} | {mss} | {per} |")
    if a.pair:
        md += ["", "## Paired exact McNemar", "", "| hand | A | B | n | A ok | B ok | n10 (A ok, B fail) | n01 (A fail, B ok) | p |",
               "|---|---|---|---|---|---|---|---|---|"]
        for p in a.pair:
            hand, sa, ca, sb, cb = p.split("|")
            A, B = G.get((hand, sa, ca), {}), G.get((hand, sb, cb), {})
            eps = sorted(set(A) & set(B))
            n10 = sum(A[e]["success"] and not B[e]["success"] for e in eps); n01 = sum(B[e]["success"] and not A[e]["success"] for e in eps)
            md.append(f"| {hand} | {sa} x{ca} | {sb} x{cb} | {len(eps)} | {sum(A[e]['success'] for e in eps)} | "
                      f"{sum(B[e]['success'] for e in eps)} | {n10} | {n01} | {mcnemar(n10, n01):.4g} |")
    md += ["", "## Failure stages (failure_stages.py)", "",
           "failed at = first stage not reached; wrist err = vs KITE's executed state at the same step (same hand, episode), "
           "at first physical contact, else at the first closing step.", "",
           "| hand | system | calls | failed at: contact / grasp / lift / carry / success; succeeded | max wrist step mm (median) | "
           "first cb>=40 (median step; never) | wrist err at contact/closing mm, deg (median) |", "|---|---|---|---|---|---|---|"]
    for key in sorted(G):
        g = G[key].values(); c = Counter(v["failed_at"] or "none" for v in g)
        f = [int(v["first_cb_ge40"]) for v in g if v["first_cb_ge40"] not in ("never", "")]
        nev = sum(v["first_cb_ge40"] == "never" for v in g)
        md.append(f"| {key[0]} | {key[1]} | {key[2]} | {' / '.join(str(c.get(s, 0)) for s in ('contact', 'grasp', 'lift', 'carry', 'success', 'none'))} | "
                  f"{np.median([float(v['max_wrist_step_mm']) for v in g]):.1f} | {np.median(f) if f else '-'}; {nev} never | "
                  f"{np.median([float(v['wrist_err_mm']) for v in g]):.1f}, {np.median([float(v['wrist_err_deg']) for v in g]):.1f} |")
    md += ["", "(columns: runs that failed at approach->contact, contact->grasp, grasp->lift, lift->carry, carry->success, and successes)", "",
           "### Failure stage per object (failed at contact / grasp / lift / carry / success / none)", "",
           "| hand | system | calls | " + " | ".join(objs) + " |", "|---" * (3 + len(objs)) + "|"]
    for key in sorted(G):
        cells = []
        for o in objs:
            c = Counter(v["failed_at"] or "none" for v in G[key].values() if v["object"] == o)
            cells.append("/".join(str(c.get(s, 0)) for s in ("contact", "grasp", "lift", "carry", "success", "none")))
        md.append(f"| {key[0]} | {key[1]} | {key[2]} | " + " | ".join(cells) + " |")
    md += ["", "## Crashed / excluded runs (reported, not dropped)", ""] + ([f"- {c}" for c in crashed] or ["- none"])
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
