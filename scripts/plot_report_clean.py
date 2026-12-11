"""Report result figures, one message each (PNG + PDF in docs/figures/final/). Same inputs as
scripts/plot_result_candidates.py (committed readouts only); nothing is recomputed.

    python scripts/plot_report_clean.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_result_candidates as C  # data loaders and the shared style

OUT = C.ROOT / "docs" / "figures" / "final"
KITE, OURS, OURS_LIGHT, GREY, INK, INK2, GRID = "#2a78d6", "#eb6834", "#f6b89b", "#a3a29d", C.INK, C.INK2, C.GRID


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def title(ax, head, sub):
    ax.set_title(head, loc="left", fontsize=10.5, fontweight="bold", pad=22)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")


# 1 ------------------------------------------------------------------ task policy on KITE's hands
def fig1():
    tp = C.task_policy()
    rows = [("kite", "KITE (per-hand decoder)", KITE, None), ("rt1", "RT-1 (ours, no per-hand training)", OURS, None),
            ("rt1x3", "RT-1, 3 decoder calls per step", OURS_LIGHT, None)]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = np.arange(3)
    for i, (k, lab, col, _) in enumerate(rows):
        m = [np.mean(tp[h][k]) for h in C.KITE_HANDS]
        bars = ax.bar(x + (i - 1) * 0.27, m, 0.25, color=col, label=lab, lw=0)
        for xi, h, v in zip(x + (i - 1) * 0.27, C.KITE_HANDS, m):
            ax.scatter([xi] * 3, tp[h][k], s=7, color=INK, alpha=0.45, lw=0, zorder=3)
            ax.text(xi, v + 4, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [C.nice(h) for h in C.KITE_HANDS])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Successes / 100 (mean of 3 seeds)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=7.5)
    title(ax, "Our decoder matches KITE on Allegro and Barrett, not on Wuji",
          "Objects Placing with KITE's task policy, KITE's three hands; dots = individual seeds")
    save(fig, "r1_task_policy_kite_hands")


# 2 ------------------------------------------------------------------ offline vs closed loop
def fig2():
    import re
    md = (C.RD / "rt1_readout.md").read_text()
    val = {m.group(1): float(m.group(2)) for m in re.finditer(r"^\| (\w+) \| [0-9a-f]{16} \| ([\d.]+) \|", md, re.M)}
    live = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\| (\w+) \| (\d+)/100 \|", md, re.M)}
    fams = [("cf3e", "CF-3e"), ("bnew_tail", "B-new + tail"), ("bw1", "BW-1"), ("rt1", "RT-1")]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for pre, lab in fams:
        rs = [r for r in live if r.startswith(pre + "_") and r in val]
        xs, ys = [val[r] for r in rs], [live[r] for r in rs]
        ax.scatter(xs, ys, s=16, color=OURS, alpha=0.35, lw=0)
        mx, my = np.mean(xs), np.mean(ys)
        ax.scatter(mx, my, s=60, color=OURS, edgecolor="white", lw=1, zorder=4)
        off = {"bw1": (-10, -30), "rt1": (10, -26)}.get(pre, (8, -4))
        ax.annotate(f"{lab}\n{mx:.1f} mm, {my:.0f}/100", (mx, my), xytext=off, textcoords="offset points",
                    fontsize=8, color=INK, ha="right" if pre == "bw1" else "left")
    ax.axhline(live["kite"], color=KITE, lw=1.4, ls=(0, (4, 3)))
    ax.text(8.15, live["kite"] + 2.5, f"KITE {live['kite']}/100", color=KITE, fontsize=8)
    ax.set_xlim(8.1, 11.0)
    ax.set_ylim(-5, 100)
    ax.set_xlabel("Offline contact error on held-out LEAP hands (mm, lower is better)")
    ax.set_ylabel("Barrett successes / 100")
    ax.grid(axis="x", visible=False)
    title(ax, "Lower offline error does not mean more successes",
          "Barrett, recorded intents, 1 call per step; large dot = mean over seeds, small = each seed")
    save(fig, "r2_offline_vs_closed_loop")


# 3 ------------------------------------------------------------------ one decoder across hand families
def fig3():
    ll = C.jl(C.RD / "leap_live_readout.json")["hands"]
    nh = C.jl(C.RD / "nh2_readout.json")
    sh = C.jl(C.RD / "nh2_shadow_readout.json")["rows"]
    groups = [("LEAP family\n(5 hands)", [ll[h]["bw1_s2"]["ok"] for h in C.LEAP]),
              ("KITE's hands\n(3 hands)", [nh["partB"]["bw1_s2"][h]["ok"] for h in C.KITE_HANDS]),
              ("5 new hand\nfamilies", [nh["partA"]["bw1_s2"][h]["ok"] for h in C.NH5]),
              ("Shadow", [sh["bw1_s2"]["ok"]])]
    kite_ref = [nh["partB"]["kite"][h]["ok"] for h in C.KITE_HANDS]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for i, (lab, v) in enumerate(groups):
        ax.bar(i, np.mean(v), 0.6, color=OURS if lab != "Shadow" else GREY, lw=0)
        ax.scatter(i + np.linspace(-0.18, 0.18, len(v)) if len(v) > 1 else [i], v, s=12, color=INK, alpha=0.55,
                   lw=0, zorder=3)
        ax.text(i, 1.5 if lab != "Shadow" else 3, f"{np.mean(v):.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
                color="white" if lab != "Shadow" else INK)
    ax.plot([0.68, 1.32], [np.mean(kite_ref)] * 2, color=KITE, lw=1.5, ls=(0, (4, 2)))
    ax.text(1.34, np.mean(kite_ref), f"KITE {np.mean(kite_ref):.0f}", color=KITE, fontsize=8, va="center")
    # KITE's decoder retrained on 190k Shadow records (B4-Shadow), same 100 episodes: docs/kite_shadow_live_readout.md
    ax.plot([2.68, 3.32], [9, 9], color=KITE, lw=1.5, ls=(0, (4, 2)))
    ax.text(3.0, 11, "KITE retrained\non Shadow: 9", color=KITE, fontsize=8, ha="center", va="bottom")
    ax.set_xticks(range(4), [g[0] for g in groups])
    ax.set_ylim(0, 90)
    ax.set_ylabel("Successes / 100, GETyourKITE")
    ax.text(0, -0.2, "GETyourKITE = BW-1 s2, the decoder named in advance for these live tests.", transform=ax.transAxes,
            fontsize=7, color=INK2, va="top")
    ax.grid(axis="x", visible=False)
    title(ax, "One decoder works across hand families; Shadow defeats KITE too",
          "Recorded intents, fresh episodes; bar = mean over hands, dots = each hand")
    save(fig, "r3_across_hand_families")


# 4 ------------------------------------------------------------------ 3 calls per step
def fig4():
    tp = C.task_policy()
    hands = C.KITE_HANDS + C.LEAP + C.NH7
    d = sorted(((np.mean(tp[h]["rt1x3"]) - np.mean(tp[h]["rt1"]), h) for h in hands))
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for i, (v, h) in enumerate(d):
        ax.barh(i, v, 0.7, color=OURS if v > 0 else GREY, lw=0)
        ax.text(v + (1 if v >= 0 else -1), i, f"{v:+.0f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=7.5, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(d)), [C.nice(h) for _, h in d], fontsize=8)
    ax.set_xlim(-12, 52)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID)
    ax.set_xlabel("Change in successes / 100 from 1 to 3 decoder calls per step")
    title(ax, "Calling the decoder 3 times per step helps on 12 of 15 hands",
          "GETyourKITE (final decoder, RT-1 s0) under KITE's task policy, mean of 3 seeds")
    save(fig, "r4_three_calls_per_step")


# 5 ------------------------------------------------------------------ LEAP variants (named tests only)
def fig5():
    import re
    md = (C.RD / "leap_live_readout.md").read_text()
    sec = md.split("## Paired difference")[1].split("##")[0]
    rows = {}
    for m in re.finditer(r"^\| (leap\w+) \| (.+) \|$", sec, re.M):
        cells = [c.strip() for c in m.group(2).split("|")]
        rows[m.group(1)] = [tuple(float(x) for x in re.match(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]",
                                                              c).groups()) for c in cells]
    dec = [(0, "GETyourKITE, first version (CF-3e)", GREY, "X"), (2, "GETyourKITE (BW-1 s2)", OURS, "o")]  # column order cf3e, bnew, bw1, rt1
    variants = ["leapfs", "leapjc", "leapgeo", "leapcomb"]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for vi, v in enumerate(variants):
        for j, (col, lab, c, m) in enumerate(dec):
            y = -vi + (0.15 if j == 0 else -0.15)
            est, lo, hi = rows[v][col]
            ax.plot([lo, hi], [y, y], color=c, lw=2)
            ax.scatter(est, y, s=40, color=c, marker=m, edgecolor="white", lw=0.8, zorder=3,
                       label=lab if vi == 0 else None)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.axvspan(-40, 0, color="#f2f1ee", zorder=0)
    ax.text(-38, 0.45, "worse than nominal", fontsize=7.5, color=INK2)
    ax.set_yticks([-i for i in range(4)], [C.nice(v).replace("LEAP: ", "").capitalize() for v in variants])
    ax.set_xlim(-40, 40)
    ax.set_ylim(-3.6, 0.7)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID)
    ax.set_xlabel("Variant minus nominal LEAP hand (percentage points, 95 % CI)")
    ax.legend(loc="lower right", fontsize=8)
    title(ax, "No clear drop on held-out LEAP variants",
          "Final untouched set s13000000, recorded intents; the two decoders tested in advance")
    save(fig, "r5_leap_variants")


# 6 ------------------------------------------------------------------ where episodes fail (Barrett)
def fig6():
    nh = C.parse_stages((C.RD / "nh2_readout.md").read_text())["barrett"]
    rows = [(["kite"], "KITE"), (["cf3e_s0"], "GETyourKITE,\nfirst version"), (["bnew_tail_s1", "bw1_s2"], "GETyourKITE")]
    cats = [("never touched the object", lambda s: s[0], "#d9d8d3"),
            ("touched, never lifted", lambda s: s[1] + s[2], "#9b9a94"),
            ("lifted, not placed", lambda s: s[3] + s[4], "#55544f"),
            ("success", lambda s: s[5], "#0aac23")]
    fig, ax = plt.subplots(figsize=(6.0, 2.2))
    for i, (r, lab) in enumerate(rows):
        left = 0
        for j, (cl, f, c) in enumerate(cats):
            n = np.mean([f(nh[k]) for k in r])
            ax.barh(-i, n, left=left, color=c, height=0.7, edgecolor="white", lw=1.2, label=cl if i == 0 else None)
            if n >= 8:
                ax.text(left + n / 2, -i, f"{n:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if j else INK)
            left += n
    ax.set_yticks([-i for i in range(len(rows))], [l for _, l in rows])
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Episodes of 100 (Barrett, recorded intents, fresh set s11000000)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=4, fontsize=7.5)
    title(ax, "The first GETyourKITE never reached the object; the current one succeeds nearly as often as KITE",
          "Furthest stage each episode reached; GETyourKITE = mean of B-new + tail s1 and BW-1 s2")
    save(fig, "r6_where_episodes_fail")


if __name__ == "__main__":
    C.OUT = OUT
    for f in (fig2, fig3, fig4, fig5, fig6):  # fig1 (r1) is superseded by plot_report_main.fig6
        f()
