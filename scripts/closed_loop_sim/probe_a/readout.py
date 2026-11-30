"""Probe A readout, exactly as fixed in RUN_RECORD.md (thresholds, joint sets, tests). Evaluation only.

    python scripts/closed_loop_sim/probe_a/readout.py --out-root PA_OUT --report REPORT.md [--hands barrett wuji allegro]

Reads PA_OUT/runs/<hand>/<row>/<ep>/ (probe_a/one.sh). Each arm is compared with A0 on the episodes both have.
Runs count as crashed when: the done file is not rc=0, there is no score file, exit_code != 0, or the analysis raised.
Crashes are listed per row and are left out of every test. Writes REPORT.md plus per_run.csv next to it.
"""
import argparse
import csv
import importlib.util
import json
import math
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("failure_stages", HERE.parent / "failure_stages.py")
FS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(FS)

ROWS = ["A0", "A1", "A2", "A3", "A4", "kite", "cf3e"]
ARMS = ["A1", "A2", "A3", "A4"]
FLEX = {"barrett": [6, 7, 9, 10, 12, 13],
        "wuji": [10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 8, 9],
        "allegro": [7, 8, 9, 11, 12, 13, 15, 16, 17, 20, 21]}
CLOSE_DEG = {"barrett": 5.0, "wuji": 3.0, "allegro": 3.0}
PEN_C2_MM = {"barrett": 26.0, "wuji": 16.0, "allegro": 5.0}
PEN_C1_MM, PUSH_MM, TILT_DEG, SETTLE = 5.0, 30.0, 30.0, 8
FLAGS = ["a_push", "b_tilt", "c1_pen5", "c2_pen", "d_clamp"]


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def run_metrics(hand, d, ref):
    done = (d / "done").read_text().strip() if (d / "done").exists() else "missing"
    if done != "rc=0":
        raise RuntimeError(f"done {done}")
    sf = list(d.glob("scores_placing_*.json"))
    if not sf:
        raise RuntimeError("no score file")
    S = json.loads(sf[0].read_text())
    if S.get("exit_code", 0) != 0:
        raise RuntimeError(f"exit_code {S.get('exit_code')}")
    e = S["episodes"][0]
    st = FS.analyse(d, ref, d / "lag" / "per_step.csv")
    rt = np.load(d / "rollout_trace.npz", allow_pickle=False); ex = np.load(d / "execution_trace.npz")
    n = int(rt["completed_steps"][0])
    ob = rt["object_pose_before"][:n].astype(np.float64)
    ph = FS._phase_cache[(str(rt["contact_source_pt_path"]), int(rt["contact_episode_indices"][0]))][:n]
    close_end = int(np.flatnonzero(ph == 2)[-1])
    c = ex["object_contacts_at_step_end"][:n] > 0
    touch = int(np.argmax(c)) if c.any() else None
    push = float(np.linalg.norm(ob[max(touch, close_end), :3] - ob[touch, :3]) * 1000) if touch is not None else None
    z = Rotation.from_quat(ob[:, [4, 5, 6, 3]]).apply([0, 0, 1]); tilt = np.degrees(np.arccos(np.clip(z @ z[SETTLE], -1, 1)))
    lift_t = e["stage_done_s"].get("lift"); lift_step = int(round(lift_t / float(rt["dt"]))) if lift_t is not None else n
    q = rt["low_level_q_input_world"][:n].astype(np.float64)
    fl = np.degrees(q[:, FLEX[hand]].mean(1))
    if touch is not None:
        up = np.flatnonzero(fl[touch:] >= fl[touch] + CLOSE_DEG[hand])
        close_after = int(up[0]) if len(up) else None
        flex_max = float(fl[touch:].max())
    else:
        close_after, flex_max = None, None
    pen = float(e["max"]["agent_penetration"]) * 1000
    gain = None
    if (d / "j1_gain.npz").exists():
        g = np.load(d / "j1_gain.npz"); nf = g["q_cmd"].shape[1] - 6
        gain = {"clamped": int(g["n_clamped"].sum()), "steps": int(len(g["n_clamped"])),
                "rate": float(g["n_clamped"].sum()) / (len(g["n_clamped"]) * nf), "pred_outside": int(g["n_pred_outside_limits"].sum())}
    md = ex["hand_object_min_dist_at_step_end"][:n] if "hand_object_min_dist_at_step_end" in ex.files else None
    return {
        "success": int(bool(e["success"])), "score": float(e["score"]), "object": e["object_id"],
        "stage_reached": st["stage_reached"], "failed_at": st["failed_at"] or "none",
        "cb": FS.contact_before(d / "lag" / "per_step.csv")[5:36],
        "touch": touch, "close_after_touch": close_after, "flex_max_after_touch": flex_max,
        "push_mm": push, "tilt_before_lift_deg": float(tilt[SETTLE:close_end + 1].max()),
        "tilt_to_liftdone_deg": float(tilt[SETTLE:max(SETTLE + 1, lift_step)].max()), "pen_mm": pen,
        "a_push": int(push is not None and push > PUSH_MM), "b_tilt": int(tilt[SETTLE:close_end + 1].max() > TILT_DEG),
        "c1_pen5": int(pen > PEN_C1_MM), "c2_pen": int(pen > PEN_C2_MM[hand]),
        "d_clamp": int(gain is not None and gain["clamped"] > 0), "clamp_rate": gain["rate"] if gain else 0.0,
        "pred_outside_limits": gain["pred_outside"] if gain else None,
        "min_dist_step_end_mm": float(np.min(md) * 1000) if md is not None and np.isfinite(md).any() else None,
        "max_wrist_step_mm": st["max_wrist_step_mm"],
    }


def med(v):
    v = [x for x in v if x is not None]
    return f"{np.median(v):.1f}" if v else "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--hands", nargs="+", default=["barrett", "wuji", "allegro"])
    a = ap.parse_args()
    R = a.out_root / "runs"
    md = ["# Probe A readout (s3000000; RUN_RECORD.md)", ""]
    per_run = []
    for hand in a.hands:
        G, crashed = {}, []
        for row in ROWS:
            G[row] = {}
            for d in sorted((R / hand / row).glob("*"), key=lambda p: int(p.name)) if (R / hand / row).exists() else []:
                ep = int(d.name)
                try:
                    m = run_metrics(hand, d, R / hand / "kite" / d.name)
                except Exception as exc:  # reported, never dropped silently
                    crashed.append(f"{row} ep{ep}: {type(exc).__name__}: {exc}"); continue
                G[row][ep] = m
                per_run.append({"hand": hand, "row": row, "episode": ep, **{k: v for k, v in m.items() if k != "cb"}})
        objs = sorted({m["object"] for g in G.values() for m in g.values()})
        md += [f"## {hand}", "", "| row | n | success | Wilson 95% | mean score | cb mean | cb max | frac>=40 | failed at c/g/l/ca/s; ok | "
               "touch->close median (never) | max flex after touch median | max wrist step mm median | " + " | ".join(objs) + " |",
               "|---" * (12 + len(objs)) + "|"]
        for row in ROWS:
            g = G[row]; n = len(g)
            if not n:
                md.append(f"| {row} | 0 |" + " |" * (11 + len(objs))); continue
            k = sum(m["success"] for m in g.values()); lo, hi = wilson(k, n)
            fc = Counter(m["failed_at"] for m in g.values())
            nev = sum(m["touch"] is not None and m["close_after_touch"] is None for m in g.values())
            per = " | ".join(f"{sum(m['success'] for m in g.values() if m['object'] == o)}/{sum(m['object'] == o for m in g.values())}" for o in objs)
            md.append(f"| {row} | {n} | {k}/{n} ({100 * k / n:.1f}%) | [{100 * lo:.1f}, {100 * hi:.1f}] | {100 * np.mean([m['score'] for m in g.values()]):.1f}% | "
                      f"{np.mean([m['cb'].mean() for m in g.values()]):.1f} | {max(m['cb'].max() for m in g.values()):.1f} | "
                      f"{np.mean([(m['cb'] >= 40).any() for m in g.values()]):.2f} | "
                      f"{'/'.join(str(fc.get(s, 0)) for s in ('contact', 'grasp', 'lift', 'carry', 'success'))}; {fc.get('none', 0)} | "
                      f"{med([m['close_after_touch'] for m in g.values()])} ({nev}) | {med([m['flex_max_after_touch'] for m in g.values()])} | "
                      f"{med([m['max_wrist_step_mm'] for m in g.values()])} | {per} |")
        md += ["", f"### {hand}: arms vs A0, exact McNemar on success (Holm across A1-A4)", "",
               "| arm | n paired | arm ok | A0 ok | n10 (arm ok, A0 fail) | n01 | p | Holm p |", "|---|---|---|---|---|---|---|---|"]
        res = []
        for arm in ARMS:
            eps = sorted(set(G[arm]) & set(G["A0"]))
            n10 = sum(G[arm][e]["success"] and not G["A0"][e]["success"] for e in eps)
            n01 = sum(G["A0"][e]["success"] and not G[arm][e]["success"] for e in eps)
            res.append((arm, eps, n10, n01, mcnemar(n10, n01)))
        adj = holm([r[4] for r in res]) if res else []
        for (arm, eps, n10, n01, p), h in zip(res, adj):
            md.append(f"| {arm}{' (PRIMARY)' if arm == 'A2' else ''} | {len(eps)} | {sum(G[arm][e]['success'] for e in eps)} | "
                      f"{sum(G['A0'][e]['success'] for e in eps)} | {n10} | {n01} | {p:.4g} | {h:.4g} |")
        md += ["", f"### {hand}: overshoot flags (rate; McNemar vs A0 on the flag, same episodes)", "",
               "| row | " + " | ".join(FLAGS) + " | clamp rate (mean) | pen mm median | push mm median | tilt-before-lift deg median | tilt to lift done >30 (descr.) |",
               "|---" * (6 + len(FLAGS)) + "|"]
        for row in ROWS:
            g = G[row]
            if not g:
                continue
            cells = []
            for f in FLAGS:
                r = np.mean([m[f] for m in g.values()])
                if row in ARMS:
                    eps = sorted(set(g) & set(G["A0"]))
                    b = sum(g[e][f] and not G["A0"][e][f] for e in eps); c = sum(G["A0"][e][f] and not g[e][f] for e in eps)
                    cells.append(f"{r:.2f} (n10 {b}, n01 {c}, p {mcnemar(b, c):.3g})")
                else:
                    cells.append(f"{r:.2f}")
            md.append(f"| {row} | " + " | ".join(cells) + f" | {np.mean([m['clamp_rate'] for m in g.values()]):.4f} | "
                      f"{med([m['pen_mm'] for m in g.values()])} | {med([m['push_mm'] for m in g.values()])} | "
                      f"{med([m['tilt_before_lift_deg'] for m in g.values()])} | {np.mean([m['tilt_to_liftdone_deg'] > 30 for m in g.values()]):.2f} |")
        md += ["", f"### {hand}: crashed / excluded runs", ""] + ([f"- {c}" for c in crashed] or ["- none"]) + [""]
    a.report.write_text("\n".join(md) + "\n")
    keys = list(dict.fromkeys(k for r in per_run for k in r))
    with open(a.report.with_name("per_run.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(per_run)
    print("\n".join(md))


if __name__ == "__main__":
    main()
