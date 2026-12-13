"""All report figures (PNG + PDF). Data loaders and the shared style are in scripts/report_data.py; nothing is
recomputed.

    python scripts/plot_report.py                   # report versions: no title, larger fonts -> docs/figures/final/
    python scripts/plot_report.py --with-title      # hub versions: message title, original font size, captions.json
                                                    #   -> docs/figures/final/with_title/
    python scripts/plot_report.py --only fig1 r3    # just these figures

Main figures                                         Candidate figures (teammates pick)
  fig1  offline, unseen LEAP test splits               r2  offline error vs closed-loop success
  fig2  examples KITE needs to match GETyourKITE       r3  one decoder across hand families
  fig5  every way of reusing KITE's decoder            r4  change from 3 decoder calls per step
  fig6  task policy on KITE's three hands              r5  held-out LEAP variants vs nominal
  fig7  task policy on 12 hands without a KITE decoder r6  where episodes fail (Barrett)

Which model stands behind "GETyourKITE" (stated in each caption):
  offline (fig1, 2, 5)          B-new + tail, the decoder with the lowest validation error; mean of its 3 training seeds
  task policy (fig6, 7, r4)     RT-1 s0, the final decoder (one DAgger round on Barrett and Allegro)
  recorded intents (r3, r5)     BW-1 s2, the decoder named in advance for the live tests
  r6                            mean of B-new + tail s1 and BW-1 s2
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_data as D

ap = argparse.ArgumentParser()
ap.add_argument("--with-title", action="store_true", help="hub versions with title -> docs/figures/final/with_title/")
ap.add_argument("--only", nargs="+", metavar="FIG", help="e.g. fig1 r3")
ARGS = ap.parse_args()
TITLES = ARGS.with_title
FS = 1.0 if TITLES else 1.3  # font scale: the report text width is narrow
OUT = D.ROOT / "docs" / "figures" / "final" / ("with_title" if TITLES else "")
plt.rcParams.update({k: plt.rcParams[k] * FS for k in ("font.size", "axes.titlesize", "axes.labelsize",
                                                        "legend.fontsize")})

# Main figures: KITE, KITE adapted to the hand, GETyourKITE, GETyourKITE with 3 calls per step, reference.
KITE, ADAPT, GET, GET3, REF = "#2a78d6", "#1baf7a", "#eb6834", "#a8431a", "#8a8984"
# Candidate figures: our decoder, lighter variant, grey.
OURS, OURS_LIGHT, GREY = "#eb6834", "#f6b89b", "#a3a29d"
INK, INK2, GRID = D.INK, D.INK2, D.GRID
# Figures in the report (fig1, fig2, r2) are drawn at their printed size, so LaTeX does not rescale them: text 8 pt,
# value labels 7 pt. Page text width 5.5 in (CoRL template, \textwidth = 397.5 pt).
PAPER_RC = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
            "legend.fontsize": 8}
TEXT_W = 5.5
NAME = "GETyourKITE" if TITLES else "Ours"  # the report's tables say "Ours: <recipe>"
B3_LAB = "B3: KITE head fine-tuned"
B4_LAB = "B4: KITE head + trunk retrained"
FOOTNOTES = {}  # figure -> caption note; not drawn, written to captions.json with --with-title


def fs(x):
    return x * FS


def sz(hub, paper):
    """Font size: hub value (scaled) with --with-title, absolute print size in the report."""
    return fs(hub) if TITLES else paper


def paper_rc(func):
    """Report figures: draw with the absolute print font sizes (PAPER_RC)."""
    def wrap():
        if TITLES:
            return func()
        with plt.rc_context(PAPER_RC):
            return func()
    wrap.__name__ = func.__name__
    return wrap


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    if fig in FOOTNOTES and TITLES:
        cap = OUT / "captions.json"
        d = json.loads(cap.read_text()) if cap.exists() else {}
        d[name] = FOOTNOTES.pop(fig)
        cap.write_text(json.dumps(d, indent=1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white", dpi=220)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def heading(fig, head, sub, y=1.0):
    """Title of a multi-panel figure (only with --with-title)."""
    if not TITLES:
        return
    fig.text(0.01, y + 0.07, head, fontsize=fs(11), fontweight="bold", ha="left", va="bottom")
    fig.text(0.01, y + 0.03, sub, fontsize=fs(8.5), color=INK2, ha="left", va="bottom")


def title(ax, head, sub):
    """Title of a single-panel figure (only with --with-title)."""
    if not TITLES:
        return
    ax.set_title(head, loc="left", fontsize=fs(10.5), fontweight="bold", pad=22)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=fs(8), color=INK2, va="bottom")


def foot(fig, text, y=-0.06):
    FOOTNOTES[fig] = text


def offline_data():
    base = json.loads((D.CLUSTER / "b0-ds.baselines.json").read_text())["results"]
    b3, b4, b3curve, split_of = defaultdict(dict), defaultdict(dict), defaultdict(dict), {}
    for f in (D.CLUSTER / "b3").glob("*.json"):
        d = json.loads(f.read_text())
        split_of[d["hand"]] = d["split"]
        b3curve[d["hand"]][d["train_examples"]] = d["selected"]["contact_mm"]
        b3curve[d["hand"]][0] = d["curve"][0]["contact_mm"]
        if d["train_examples"] == 16000:
            b3[d["split"]][d["hand"]] = d["selected"]["contact_mm"]
    for f in (D.CLUSTER / "b4").glob("*/test.json"):
        d = json.loads(f.read_text())
        b4[d["split"]][d["hand"]] = d["test"]["contact_mm"]
    return base, b3, b4, b3curve, split_of


GET_FOOT = "GETyourKITE = our decoder with the lowest validation error (B-new + tail); mean of 3 training seeds."


# ---------------------------------------------------------------- Fig 1: offline, unseen LEAP hands
@paper_rc
def fig1():
    base, b3, b4, _, _ = offline_data()
    S = D.SPLITS
    g = [D.get_split(s) for s in S]  # GETyourKITE (B-new + tail), one value per seed
    allb4 = [v for d in b4.values() for v in d.values()]
    b3big = defaultdict(list)  # B3 on all 200k examples, the data B4 retrains on (amendment 2026-12-11)
    for f in (D.CLUSTER / "b3_200k").glob("*.json"):
        d = json.loads(f.read_text())
        b3big[d["split"]].append(d["selected"]["contact_mm"])
    rows = [("Hand not moving", REF, [base[s]["no_movement"]["contact_mm"] for s in S], None, None),
            ("B1: KITE zero-shot, rows sliced", KITE, [base[s]["b1"]["contact_mm"] for s in S], None, None),
            ("B2: KITE zero-shot, rows reassigned", "#7fb2ea", [base[s]["b2"]["contact_mm"] for s in S],
             None, None),
            (B3_LAB, ADAPT, [np.mean(b3big[s]) for s in S], None, "////"),
            (f"{NAME} (B-new + tail), zero-shot", GET, [np.mean(v) for v in g],
             np.array([[np.mean(v) - min(v) for v in g], [max(v) - np.mean(v) for v in g]]), None)]
    fig, ax = plt.subplots(figsize=(8.0, 3.3) if TITLES else (TEXT_W - 0.3, 1.95))
    fig.subplots_adjust(left=0.075, right=0.99)
    x = np.arange(len(S))
    ax.axhspan(min(allb4), max(allb4), color=ADAPT, alpha=0.25, lw=0, zorder=5)
    ax.axhline(np.mean(allb4), color="#0d6e4c", lw=1.6, ls=(0, (4, 3)), zorder=5,
               label=B4_LAB)
    w = 0.165 if TITLES else 0.188  # report: wider bars so neighbouring value labels do not touch
    for i, (lab, col, vals, err, hatch) in enumerate(rows):
        bars = ax.bar(x + (i - 2) * w, vals, w * 0.9, color=col, label=lab, yerr=err, hatch=hatch,
                      edgecolor="white" if hatch else None, lw=0, error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=sz(6.5, 6),
                    color=INK, fontweight="bold" if col == GET else None)
    ax.set_xticks(x, [f"{D.SPLIT_LABEL[s]}\n({base[s]['hands']} hands)" for s in S])
    ax.set_ylabel("Contact error (mm)\nlower is better")
    ax.set_ylim(0, 19)
    ax.set_yticks([0, 5, 10, 15])
    ax.grid(axis="x", visible=False)
    hs, ls = ax.get_legend_handles_labels()  # legend in bar order, B4 (the line) after B3
    order = [1, 2, 3, 4, 0, 5]
    ax.legend([hs[i] for i in order], [ls[i] for i in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.2 if TITLES else -0.24), ncol=2, fontsize=sz(7.8, 8), columnspacing=1.2,
              handlelength=1.8)
    heading(fig, "With no data of the new hand, GETyourKITE beats KITE fine-tuned on 200k examples",
            "Offline contact error on 670 LEAP hands no decoder was trained on, four held-out test splits", y=0.92)
    foot(fig, GET_FOOT + " Fine-tuned and retrained KITE: 3 hands per split; whiskers: range over seeds.", y=-0.2)
    save(fig, "fig1_offline_test_splits")


# ---------------------------------------------------------------- Fig 2: examples KITE needs
@paper_rc
def fig2():
    _, _, _, curve, split_of = offline_data()
    b4 = {}
    for f in (D.CLUSTER / "b4").glob("*/test.json"):
        d = json.loads(f.read_text())
        b4[d["hand"]] = d["test"]["contact_mm"]
    for f in (D.CLUSTER / "b3_200k").glob("*.json"):  # B3 on all 200k examples (amendment 2026-12-11)
        d = json.loads(f.read_text())
        curve[d["hand"]][200000] = d["selected"]["contact_mm"]
    sh_dir = D.NEW / "shadow" / "stage2"
    sh = json.loads((sh_dir / "get_rows.json").read_text())["results"]["shadow"]["x1"]
    k_sh = [json.loads((sh_dir / f"kite_{n}.json").read_text())["results"]["x1"]["corr_mm"]
            for n in ("3b1", "b3_1000", "b3_4000", "b3_16000", "b3_190000", "b4")]
    get_sh = np.mean([sh[f"bnew_tail_s{i}"]["corr_mm"] for i in range(3)])
    fig, axs = plt.subplots(1, 6, figsize=(9.6, 3.0) if TITLES else (TEXT_W - 0.8, 1.8),
                            gridspec_kw=dict(wspace=0.12, width_ratios=[1, 1, 1, 1, 0.12, 1.05]))
    axs[4].set_visible(False)  # spacer: Shadow has its own y scale and tick labels
    axes = [axs[0], axs[1], axs[2], axs[3], axs[5]]
    fig.subplots_adjust(left=0.075, right=0.985)
    for j, (ax, split) in enumerate(zip(axes[:4], D.SPLITS)):
        hands = sorted(h for h in curve if split_of[h] == split)
        mean = [np.mean([curve[h][n] for h in hands]) for n in (0, 1000, 4000, 16000, 200000)]
        mb4 = np.mean([b4[h] for h in hands])
        get = np.mean(D.get_split(split))  # ours: all hands of the split, as in fig1 (KITE: its 3 hands)
        panel(ax, mean, mb4, get, D.SPLIT_LABEL[split], 200)
        ax.set_ylim(5, 19)
        ax.set_yticks([5, 10, 15])
        if j:
            ax.set_yticklabels([])
    panel(axes[4], k_sh[:5], k_sh[5], get_sh, "Shadow (new family)", 190)
    axes[4].set_ylim(3, 33)
    axes[4].set_yticks([10, 20, 30])
    axes[0].set_ylabel("Contact error (mm)\nlower is better")
    fig.supxlabel("Examples of the new hand that KITE is trained on" if TITLES else
                  "Records of the new hand that KITE is trained on (thousands)", fontsize=sz(9, 8), y=-0.05 if TITLES else -0.1)
    ms = 1 if TITLES else 0.8
    h = [plt.Line2D([], [], color=KITE, lw=2, marker="o", ms=5 * ms, mec="white", label=B3_LAB),
         plt.Line2D([], [], color=ADAPT, lw=0, marker="D", ms=6 * ms, mec="white", label=B4_LAB),
         plt.Line2D([], [], color=GET, lw=2.2, label=f"{NAME} (B-new + tail), zero-shot")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.1 if TITLES else -0.13),
               ncol=2 if not TITLES else 3, fontsize=sz(8, 8), columnspacing=1.2)
    heading(fig, "Fine-tuning KITE's head stays above GETyourKITE even on 200k examples; retraining the trunk too gets below",
            "LEAP: the 12 unseen hands KITE was fine-tuned on (3 per split); Shadow: a hand family new to KITE and to us",
            y=1.0)
    foot(fig, GET_FOOT, y=-0.2)
    save(fig, "fig2_per_hand_adaptation")


def panel(ax, kite5, kite_last, get, title, lastlab):
    pos = np.array([0, 1, 2, 3, 4.5])  # the step from 16k to 200k is larger: a wider gap
    ms, lw = (5, 2) if TITLES else (4, 1.6)
    ax.plot(pos, kite5, "-o", color=KITE, lw=lw, ms=ms, mec="white", mew=0.8, zorder=3)
    ax.plot([pos[4], pos[4]], [kite5[4], kite_last], color=ADAPT, lw=1, ls=(0, (2, 2)))
    ax.plot(pos[4], kite_last, "D", color=ADAPT, ms=ms + 1, mec="white", mew=0.8, zorder=4)
    ax.axhline(get, color=GET, lw=lw + 0.2, zorder=2)
    ax.text(0.04, get, f"{NAME} {get:.1f}", fontsize=sz(7, 7), color=INK, fontweight="bold", va="bottom",
            transform=ax.get_yaxis_transform())
    vs = sz(6.8, 7)  # value labels: start, last fine-tuned point, retrained
    ax.annotate(f"{kite5[0]:.1f}", (pos[0], kite5[0]), xytext=(4, 2), textcoords="offset points", fontsize=vs,
                color=INK2, va="bottom")
    ax.annotate(f"{kite5[4]:.1f}", (pos[4], kite5[4]), xytext=(3, 4), textcoords="offset points", fontsize=vs,
                color=INK2, ha="right", va="bottom")
    ax.annotate(f"{kite_last:.1f}", (pos[4], kite_last), xytext=(-5, 0), textcoords="offset points", fontsize=vs,
                color=INK2, ha="right", va="center")
    ax.set_xticks(pos, ["0", "1k", "4k", "16k", f"{lastlab}k"] if TITLES else ["0", "1", "4", "16", str(lastlab)],
                  fontsize=sz(6.8, 7))
    ax.set_xlim(-0.4, 4.9)
    ax.set_title(title, loc="left", fontsize=sz(9, 8))
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------- Fig 5: every way of reusing KITE
def fig5():
    base, b3, b4, _, _ = offline_data()
    per_hand = defaultdict(dict)
    for line in (D.CLUSTER / "b0-ds.baselines.hands.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "contact_mm" in r:
            per_hand[(r["split"], r["mode"])][r["hand"]] = r["contact_mm"]
    rows = [("Hand not moving", REF, "o"), ("KITE, decoder unchanged", KITE, "o"),
            ("KITE, decoder rows sliced", KITE, "o"), ("KITE, decoder rows reassigned", KITE, "o"),
            ("KITE fine-tuned, 16k examples", ADAPT, "D"), ("KITE retrained, 200k examples", ADAPT, "D")]
    fig, axes = plt.subplots(1, 4, figsize=(10.2, 3.5), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(rows))[::-1]
    mean_of = lambda d: (np.mean(list(d.values())), len(d)) if d else None
    for ax, split in zip(axes, D.SPLITS):
        nh = base[split]["hands"]
        entries = [(base[split]["no_movement"]["contact_mm"], nh), mean_of(per_hand[(split, "clamped")]),
                   (base[split]["b1"]["contact_mm"], nh), (base[split]["b2"]["contact_mm"], nh),
                   mean_of(b3[split]), mean_of(b4[split])]
        get = float(np.mean(D.get_split(split)))
        ax.axvspan(5, get, color=GET, alpha=0.07, lw=0)
        ax.axvline(get, color=GET, lw=2.2, zorder=2)
        ax.text(get + 0.3, y[0] + 0.95, f"GETyourKITE {get:.1f}", fontsize=fs(7.5), color=INK, fontweight="bold",
                va="center")
        for yy, (lab, col, m), e in zip(y, rows, entries):
            if e is None:
                ax.text(12, yy, "not defined", va="center", ha="center", fontsize=fs(7), color=INK2, style="italic")
                continue
            v, n = e
            ax.plot(v, yy, m, ms=7 if m == "o" else 6, color=col, mec="white", mew=0.8, zorder=3)
            ax.text(v + 0.4, yy + 0.32, f"{v:.1f}" + (f" ({n} hands)" if n != nh else ""), fontsize=fs(6.8), color=INK)
        ax.set_title(f"{D.SPLIT_LABEL[split]}\n({nh} hands)", loc="left", fontsize=fs(9))
        ax.set_xlim(5, 19)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [r[0] for r in rows])
    axes[0].set_ylim(-0.6, len(rows) + 0.3)
    fig.supxlabel("Contact error (mm), lower is better; shaded: better than GETyourKITE", fontsize=fs(9), y=-0.03)
    heading(fig, "GETyourKITE beats every way of reusing KITE's decoder, except retraining it on 200k examples",
            "Offline contact error on unseen LEAP hands, four held-out test splits; GETyourKITE uses no data of the hand",
            y=0.93)
    foot(fig, GET_FOOT + " 'Decoder unchanged' needs all of LEAP's links, so it is not defined where links are missing.",
         y=-0.1)
    save(fig, "fig5_all_baselines")


# ---------------------------------------------------------------- Fig 6: task policy on KITE's hands
def fig6():
    tp = D.task_policy()
    hands = ["barrett", "allegro", "wuji"]
    xl = {"barrett": "Barrett\n(in our training data)", "allegro": "Allegro\n(in our training data)",
          "wuji": "Wuji\n(new to GETyourKITE)"}
    rows = [("kite", "KITE, its own decoder for this hand", KITE), ("rt1", "GETyourKITE", GET),
            ("rt1x3", "GETyourKITE, 3 decoder calls per step", GET3)]
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    fig.subplots_adjust(left=0.075, right=0.99)
    x = np.arange(3)
    for i, (k, lab, col) in enumerate(rows):
        for xi, h in zip(x + (i - 1) * 0.27, hands):
            v = tp[h][k]
            ax.bar(xi, np.mean(v), 0.25, color=col, lw=0, label=lab if h == hands[0] else None)
            ax.scatter([xi] * 3, v, s=12, facecolor="white", edgecolor=INK, lw=0.7, zorder=3,
                       label="one policy seed (100 episodes)" if (h == hands[0] and i == 0) else None)
            ax.text(xi, max(v) + 2.5, f"{sum(v)}", ha="center", fontsize=fs(7.8), color=INK,
                    fontweight="bold" if k != "kite" else None)
    ax.set_xticks(x, [xl[h] for h in hands])
    ax.set_ylabel("Task success (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=fs(7.8))
    heading(fig, "With KITE's task policy, GETyourKITE nearly matches KITE on Allegro and beats it on Barrett",
            "Objects Placing driven by KITE's trained task policy; 3 policy seeds x 100 episodes; number = successes of 300",
            y=0.92)
    foot(fig, "GETyourKITE = our final decoder (RT-1 s0). On Wuji, a hand it was not trained on, KITE's own decoder "
              "stays ahead (240 vs 61-105).", y=-0.27)
    save(fig, "fig6_task_policy")


# ---------------------------------------------------------------- Fig 7: hands KITE has no decoder for
def fig7():
    tp = D.task_policy()
    groups = [("LEAP: nominal hand and 4 held-out variants", D.LEAP), ("Hand families new to us and to KITE", D.NH7)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), sharey=True,
                             gridspec_kw=dict(width_ratios=[5, 7], wspace=0.05))
    fig.subplots_adjust(left=0.065, right=0.99)
    for ax, (g, hands) in zip(axes, groups):
        x = np.arange(len(hands))
        for i, (k, lab, col) in enumerate([("rt1", "GETyourKITE", GET),
                                           ("rt1x3", "GETyourKITE, 3 decoder calls per step", GET3)]):
            m = [np.mean(tp[h][k]) for h in hands]
            ax.bar(x + (i - 0.5) * 0.38, m, 0.36, color=col, lw=0, label=lab)
            for xi, h in zip(x + (i - 0.5) * 0.38, hands):
                ax.text(xi, np.mean(tp[h][k]) + 1.5, f"{sum(tp[h][k])}", ha="center", fontsize=fs(6.6), color=INK)
        names = [{"leapnom": "nominal", "leapfs": "finger\nsubset", "leapjc": "joint\ncount", "leapgeo": "geometry",
                  "leapcomb": "combined"}.get(h, D.nice(h)) for h in hands]
        ax.set_xticks(x, names, fontsize=fs(7.5))
        ax.set_title(g, loc="left", fontsize=fs(9))
        ax.grid(axis="x", visible=False)
        ax.text(0.98, 0.95, "KITE: no decoder for these hands", transform=ax.transAxes, ha="right", va="top",
                fontsize=fs(7.5), color=KITE)
    axes[0].set_ylabel("Task success (%)")
    axes[0].set_ylim(0, 75)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=fs(8))
    heading(fig, "GETyourKITE picks and places with 12 hands that KITE has no decoder for",
            "Objects Placing driven by KITE's trained task policy; 3 policy seeds x 100 episodes; number = successes of 300",
            y=0.92)
    foot(fig, "GETyourKITE = our final decoder (RT-1 s0), given only each hand's URDF. KITE would need a decoder "
              "trained on data of each hand.", y=-0.1)
    save(fig, "fig7_hands_without_kite")


# ---------------------------------------------------------------- R2: offline vs closed loop
@paper_rc
def r2():
    import re
    md = (D.RD / "rt1_readout.md").read_text()
    val = {m.group(1): float(m.group(2)) for m in re.finditer(r"^\| (\w+) \| [0-9a-f]{16} \| ([\d.]+) \|", md, re.M)}
    live = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\| (\w+) \| (\d+)/100 \|", md, re.M)}
    fams = [("cf3e", "CF-3e"), ("bnew_tail", "B-new + tail"), ("bw1", "BW-1"), ("rt1", "RT-1")]
    fig, ax = plt.subplots(figsize=(5.2, 3.6) if TITLES else (0.7 * TEXT_W - 0.07, 1.65))
    for pre, lab in fams:
        rs = [r for r in live if r.startswith(pre + "_") and r in val]
        xs, ys = [val[r] for r in rs], [live[r] for r in rs]
        ax.scatter(xs, ys, s=16, color=OURS, alpha=0.35, lw=0, label="Ours, single seed" if pre == "cf3e" else None)
        mx, my = np.mean(xs), np.mean(ys)
        ax.scatter(mx, my, s=60 if TITLES else 40, color=OURS, edgecolor="white", lw=1, zorder=4,
                   label="Ours, mean over seeds" if pre == "cf3e" else None)
        if TITLES:
            off, ha, va = {"bw1": (10, -30), "rt1": (10, -26)}.get(pre, (8, -4)), ("right" if pre == "bw1" else "left"), "baseline"
        else:
            off, ha, va = {"bw1": ((-6, 6), "right", "bottom"), "rt1": ((6, -6), "left", "top"),
                           "bnew_tail": ((7, -3), "left", "top")}.get(pre, ((7, 2), "left", "bottom"))
        ax.annotate(f"{lab}\n{mx:.1f} mm, {my:.0f}/100", (mx, my), xytext=off, textcoords="offset points",
                    fontsize=sz(8, 7), color=INK, ha=ha, va=va)
    ax.axhline(live["kite"], color=KITE, lw=1.4, ls=(0, (4, 3)))
    ax.text(8.15, live["kite"] + 2.5, f"KITE {live['kite']}/100", color=INK, fontsize=sz(8, 7))
    if not TITLES:  # the hub caption explains the dots
        ax.legend(loc="lower right", fontsize=7, handletextpad=0.2, borderaxespad=0.2)
    ax.set_xlim(8.1, 11.0 if TITLES else 11.25)
    ax.set_ylim(-5, 100)
    ax.set_xlabel("Offline contact error, held-out LEAP hands (mm)")
    ax.set_ylabel("Barrett successes / 100")
    ax.grid(axis="x", visible=False)
    title(ax, "Lower offline error does not mean more successes",
          "Barrett, recorded intents, 1 call per step; large dot = mean over seeds, small = each seed")
    save(fig, "r2_offline_vs_closed_loop")


# ---------------------------------------------------------------- R3: one decoder across hand families
def r3():
    ll = D.jl(D.RD / "leap_live_readout.json")["hands"]
    nh = D.jl(D.RD / "nh2_readout.json")
    sh = D.jl(D.RD / "nh2_shadow_readout.json")["rows"]
    groups = [("LEAP family\n(5 hands)", [ll[h]["bw1_s2"]["ok"] for h in D.LEAP]),
              ("KITE's hands\n(3 hands)", [nh["partB"]["bw1_s2"][h]["ok"] for h in D.KITE_HANDS]),
              ("5 new hand\nfamilies", [nh["partA"]["bw1_s2"][h]["ok"] for h in D.NH5]),
              ("Shadow", [sh["bw1_s2"]["ok"]])]
    kite_ref = [nh["partB"]["kite"][h]["ok"] for h in D.KITE_HANDS]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for i, (lab, v) in enumerate(groups):
        ax.bar(i, np.mean(v), 0.6, color=OURS if lab != "Shadow" else GREY, lw=0)
        ax.scatter(i + np.linspace(-0.18, 0.18, len(v)) if len(v) > 1 else [i], v, s=12, color=INK, alpha=0.55,
                   lw=0, zorder=3)
        ax.text(i, 1.5 if lab != "Shadow" else 3, f"{np.mean(v):.0f}", ha="center", va="bottom", fontsize=fs(9), fontweight="bold",
                color="white" if lab != "Shadow" else INK)
    ax.plot([0.68, 1.32], [np.mean(kite_ref)] * 2, color=KITE, lw=1.5, ls=(0, (4, 2)))
    ax.text(1.34, np.mean(kite_ref), f"KITE {np.mean(kite_ref):.0f}", color=KITE, fontsize=fs(8), va="center")
    # KITE's decoder retrained on 190k Shadow records (B4-Shadow), same 100 episodes: docs/kite_shadow_live_readout.md
    ax.plot([2.68, 3.32], [9, 9], color=KITE, lw=1.5, ls=(0, (4, 2)))
    ax.text(3.0, 11, "KITE retrained\non Shadow: 9", color=KITE, fontsize=fs(8), ha="center", va="bottom")
    ax.set_xticks(range(4), [g[0] for g in groups])
    ax.set_ylim(0, 90)
    ax.set_ylabel("Successes / 100, GETyourKITE")
    # note for the caption: GETyourKITE = BW-1 s2, the decoder named in advance for these live tests
    ax.grid(axis="x", visible=False)
    title(ax, "One decoder works across hand families; Shadow defeats KITE too",
          "Recorded intents, fresh episodes; bar = mean over hands, dots = each hand")
    save(fig, "r3_across_hand_families")


# ---------------------------------------------------------------- R4: 3 calls per step
def r4():
    tp = D.task_policy()
    hands = D.KITE_HANDS + D.LEAP + D.NH7
    d = sorted(((np.mean(tp[h]["rt1x3"]) - np.mean(tp[h]["rt1"]), h) for h in hands))
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for i, (v, h) in enumerate(d):
        ax.barh(i, v, 0.7, color=OURS if v > 0 else GREY, lw=0)
        ax.text(v + (1 if v >= 0 else -1), i, f"{v:+.0f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=fs(7.5), color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(d)), [D.nice(h) for _, h in d], fontsize=fs(8))
    ax.set_xlim(-12, 52)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID)
    ax.set_xlabel("Change in successes / 100,\n3 instead of 1 decoder call per step")
    title(ax, "Calling the decoder 3 times per step helps on 12 of 15 hands",
          "GETyourKITE (final decoder, RT-1 s0) under KITE's task policy, mean of 3 seeds")
    save(fig, "r4_three_calls_per_step")


# ---------------------------------------------------------------- R5: LEAP variants (named tests only)
def r5():
    import re
    md = (D.RD / "leap_live_readout.md").read_text()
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
    ax.text(-38, 0.45, "worse than nominal", fontsize=fs(7.5), color=INK2)
    ax.set_yticks([-i for i in range(4)], [D.nice(v).replace("LEAP: ", "").capitalize() for v in variants])
    ax.set_xlim(-40, 40)
    ax.set_ylim(-3.6, 0.7)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID)
    ax.set_xlabel("Variant minus nominal LEAP hand\n(percentage points, 95 % CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, fontsize=fs(8))
    title(ax, "No clear drop on held-out LEAP variants",
          "Final untouched set s13000000, recorded intents; the two decoders tested in advance")
    save(fig, "r5_leap_variants")


# ---------------------------------------------------------------- R6: where episodes fail (Barrett)
def r6():
    nh = D.parse_stages((D.RD / "nh2_readout.md").read_text())["barrett"]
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
                ax.text(left + n / 2, -i, f"{n:.0f}", ha="center", va="center", fontsize=fs(7.5),
                        color="white" if j else INK)
            left += n
    ax.set_yticks([-i for i in range(len(rows))], [l for _, l in rows])
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Episodes of 100 (Barrett, recorded intents, fresh set s11000000)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=4, fontsize=fs(7.5))
    title(ax, "The first GETyourKITE never reached the object; the current one succeeds nearly as often as KITE",
          "Furthest stage each episode reached; GETyourKITE = mean of B-new + tail s1 and BW-1 s2")
    save(fig, "r6_where_episodes_fail")


FIGURES = {"fig1": fig1, "fig2": fig2, "fig5": fig5, "fig6": fig6, "fig7": fig7,
           "r2": r2, "r3": r3, "r4": r4, "r5": r5, "r6": r6}

if __name__ == "__main__":
    for name in ARGS.only or FIGURES:
        FIGURES[name]()
