"""Main report figures in the uniform style of docs/figures/final/ (bold message title + grey setting line), updated
numbers, our decoders shown as one "GETyourKITE". Writes docs/figures/final/fig{1,2,5,6,7}_*.{png,pdf}.

    python scripts/plot_report_main.py

Which model stands behind "GETyourKITE" (stated in each figure's footnote):
  offline (fig 1, 2, 5)    B-new + tail, the decoder with the lowest validation error; mean of its 3 training seeds
  task policy (fig 6, 7)   RT-1 s0, the final decoder (one DAgger round on Barrett and Allegro)
Inputs: the same files as scripts/plot_report_figures.py (offline) and scripts/plot_result_candidates.py (task policy).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_report_figures as F   # offline data (cluster baselines, GET offline scores)
import plot_result_candidates as C  # task-policy data

OUT = F.ROOT / "docs" / "figures" / "final"
KITE, ADAPT, GET, GET3, REF = "#2a78d6", "#1baf7a", "#eb6834", "#a8431a", "#8a8984"
INK, INK2, GRID = F.INK, F.INK2, F.GRID
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    if fig in FOOTNOTES:
        cap = OUT / "captions.json"
        d = json.loads(cap.read_text()) if cap.exists() else {}
        d[name] = FOOTNOTES.pop(fig)
        cap.write_text(json.dumps(d, indent=1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white", dpi=220)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def heading(fig, head, sub, y=1.0):
    fig.text(0.01, y + 0.07, head, fontsize=11, fontweight="bold", ha="left", va="bottom")
    fig.text(0.01, y + 0.03, sub, fontsize=8.5, color=INK2, ha="left", va="bottom")


FOOTNOTES = {}  # figure name -> note; not drawn: it goes into the report / hub caption (docs/figures/final/captions.json)


def foot(fig, text, y=-0.06):
    FOOTNOTES[fig] = text


def offline_data():
    base = json.loads((F.CLUSTER / "b0-ds.baselines.json").read_text())["results"]
    b3, b4, b3curve, split_of = defaultdict(dict), defaultdict(dict), defaultdict(dict), {}
    for f in (F.CLUSTER / "b3").glob("*.json"):
        d = json.loads(f.read_text())
        split_of[d["hand"]] = d["split"]
        b3curve[d["hand"]][d["train_examples"]] = d["selected"]["contact_mm"]
        b3curve[d["hand"]][0] = d["curve"][0]["contact_mm"]
        if d["train_examples"] == 16000:
            b3[d["split"]][d["hand"]] = d["selected"]["contact_mm"]
    for f in (F.CLUSTER / "b4").glob("*/test.json"):
        d = json.loads(f.read_text())
        b4[d["split"]][d["hand"]] = d["test"]["contact_mm"]
    return base, b3, b4, b3curve, split_of


GET_FOOT = "GETyourKITE = our decoder with the lowest validation error (B-new + tail); mean of 3 training seeds."


# ---------------------------------------------------------------- Fig 1: offline, unseen LEAP hands
def fig1():
    base, b3, b4, _, _ = offline_data()
    S = F.SPLITS
    g = [F.cf3e_split(s) for s in S]  # = GETyourKITE (B-new + tail) per seed, see plot_report_figures.GET
    allb4 = [v for d in b4.values() for v in d.values()]
    rows = [("Hand not moving", REF, [base[s]["no_movement"]["contact_mm"] for s in S], None, None),
            ("KITE zero-shot, decoder rows sliced (B1)", KITE, [base[s]["b1"]["contact_mm"] for s in S], None, None),
            ("KITE zero-shot, decoder rows reassigned (B2)", "#7fb2ea", [base[s]["b2"]["contact_mm"] for s in S],
             None, None),
            ("KITE fine-tuned on 16k examples of the hand (B3)", ADAPT, [np.mean(list(b3[s].values())) for s in S],
             None, "////"),
            ("GETyourKITE, no data of the hand", GET, [np.mean(v) for v in g],
             np.array([[np.mean(v) - min(v) for v in g], [max(v) - np.mean(v) for v in g]]), None)]
    fig, ax = plt.subplots(figsize=(8.0, 3.3))
    fig.subplots_adjust(left=0.075, right=0.99)
    x = np.arange(len(S))
    ax.axhspan(min(allb4), max(allb4), color=ADAPT, alpha=0.15, lw=0, zorder=0)
    ax.axhline(np.mean(allb4), color="#0d6e4c", lw=1.6, ls=(0, (4, 3)), zorder=5,
               label="KITE retrained on 200k examples of the hand (B4; band: range over 12 hands)")
    w = 0.165
    for i, (lab, col, vals, err, hatch) in enumerate(rows):
        bars = ax.bar(x + (i - 2) * w, vals, w * 0.9, color=col, label=lab, yerr=err, hatch=hatch,
                      edgecolor="white" if hatch else None, lw=0, error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5,
                    color=INK, fontweight="bold" if col == GET else None)
    ax.set_xticks(x, [f"{F.SPLIT_LABEL[s]}\n({base[s]['hands']} hands)" for s in S])
    ax.set_ylabel("Contact error (mm), lower is better")
    ax.set_ylim(0, 19)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.8)
    heading(fig, "With no data of the new hand, GETyourKITE beats KITE fine-tuned on 16k examples",
            "Offline contact error on 670 LEAP hands no decoder was trained on, four held-out test splits", y=0.92)
    foot(fig, GET_FOOT + " Fine-tuned and retrained KITE: 3 hands per split; whiskers: range over seeds.", y=-0.2)
    save(fig, "fig1_offline_test_splits")


# ---------------------------------------------------------------- Fig 2: examples KITE needs
def fig2():
    _, _, _, curve, split_of = offline_data()
    b4 = {}
    for f in (F.CLUSTER / "b4").glob("*/test.json"):
        d = json.loads(f.read_text())
        b4[d["hand"]] = d["test"]["contact_mm"]
    sh_dir = F.NEW / "shadow" / "stage2"
    sh = json.loads((sh_dir / "get_rows.json").read_text())["results"]["shadow"]["x1"]
    k_sh = [json.loads((sh_dir / f"kite_{n}.json").read_text())["results"]["x1"]["corr_mm"]
            for n in ("3b1", "b3_1000", "b3_4000", "b3_16000", "b4")]
    get_sh = np.mean([sh[f"bnew_tail_s{i}"]["corr_mm"] for i in range(3)])
    fig, axs = plt.subplots(1, 6, figsize=(9.6, 3.0),
                            gridspec_kw=dict(wspace=0.12, width_ratios=[1, 1, 1, 1, 0.12, 1.05]))
    axs[4].set_visible(False)  # spacer: Shadow has its own y scale and tick labels
    axes = [axs[0], axs[1], axs[2], axs[3], axs[5]]
    fig.subplots_adjust(left=0.075, right=0.985)
    pos = np.arange(5)
    for j, (ax, split) in enumerate(zip(axes[:4], F.SPLITS)):
        hands = sorted(h for h in curve if split_of[h] == split)
        mean = [np.mean([curve[h][n] for h in hands]) for n in (0, 1000, 4000, 16000)]
        mb4 = np.mean([b4[h] for h in hands])
        get = np.mean([np.mean(F.cf3e_hand(h, split)) for h in hands])
        panel(ax, mean, mb4, get, F.SPLIT_LABEL[split], "200k")
        ax.set_ylim(5, 19)
        if j:
            ax.set_yticklabels([])
    panel(axes[4], k_sh[:4], k_sh[4], get_sh, "Shadow (new hand family)", "190k")
    axes[4].set_ylim(3, 33)
    axes[0].set_ylabel("Contact error (mm), lower is better")
    fig.supxlabel("Examples of the new hand that KITE is trained on", fontsize=9, y=-0.05)
    h = [plt.Line2D([], [], color=KITE, lw=2, marker="o", ms=5, mec="white", label="KITE, fine-tuned on that many examples"),
         plt.Line2D([], [], color=ADAPT, lw=0, marker="D", ms=6, mec="white", label="KITE, retrained on the new hand"),
         plt.Line2D([], [], color=GET, lw=2.2, label="GETyourKITE, no examples of the new hand")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8)
    heading(fig, "KITE needs more than 16k examples of a new hand to match GETyourKITE, which needs none",
            "LEAP: the 12 unseen hands KITE was fine-tuned on (3 per split); Shadow: a hand family new to KITE and to us",
            y=1.0)
    foot(fig, GET_FOOT, y=-0.2)
    save(fig, "fig2_per_hand_adaptation")


def panel(ax, kite4, kite_last, get, title, lastlab):
    pos = np.arange(5)
    ax.plot(pos[:4], kite4, "-o", color=KITE, lw=2, ms=5, mec="white", mew=0.8, zorder=3)
    ax.plot([pos[3], pos[4]], [kite4[3], kite_last], color=ADAPT, lw=1, ls=(0, (2, 2)))
    ax.plot(pos[4], kite_last, "D", color=ADAPT, ms=6, mec="white", mew=0.8, zorder=4)
    ax.axhline(get, color=GET, lw=2.2, zorder=2)
    ax.text(0.05, get, f"GETyourKITE {get:.1f}", fontsize=7.5, color=INK, fontweight="bold", va="bottom",
            transform=ax.get_yaxis_transform())
    for i, v in enumerate(kite4):
        ax.text(pos[i] + 0.1, v + 0.25, f"{v:.1f}", fontsize=6.8, color=INK2)
    ax.text(pos[4] - 0.12, kite_last, f"{kite_last:.1f}", fontsize=6.8, color=INK2, ha="right", va="top")
    ax.set_xticks(pos, ["0", "1k", "4k", "16k", lastlab], fontsize=7.5)
    ax.set_xlim(-0.3, 4.4)
    ax.set_title(title, loc="left", fontsize=9)
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------- Fig 5: every way of reusing KITE
def fig5():
    base, b3, b4, _, _ = offline_data()
    per_hand = defaultdict(dict)
    for line in (F.CLUSTER / "b0-ds.baselines.hands.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "contact_mm" in r:
            per_hand[(r["split"], r["mode"])][r["hand"]] = r["contact_mm"]
    rows = [("Hand not moving", REF, "o"), ("KITE, decoder unchanged", KITE, "o"),
            ("KITE, decoder rows sliced", KITE, "o"), ("KITE, decoder rows reassigned", KITE, "o"),
            ("KITE fine-tuned, 16k examples", ADAPT, "D"), ("KITE retrained, 200k examples", ADAPT, "D")]
    fig, axes = plt.subplots(1, 4, figsize=(10.2, 3.1), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(rows))[::-1]
    mean_of = lambda d: (np.mean(list(d.values())), len(d)) if d else None
    for ax, split in zip(axes, F.SPLITS):
        nh = base[split]["hands"]
        entries = [(base[split]["no_movement"]["contact_mm"], nh), mean_of(per_hand[(split, "clamped")]),
                   (base[split]["b1"]["contact_mm"], nh), (base[split]["b2"]["contact_mm"], nh),
                   mean_of(b3[split]), mean_of(b4[split])]
        get = float(np.mean(F.cf3e_split(split)))
        ax.axvspan(5, get, color=GET, alpha=0.07, lw=0)
        ax.axvline(get, color=GET, lw=2.2, zorder=2)
        ax.text(get + 0.3, y[0] + 0.6, f"GETyourKITE {get:.1f}", fontsize=7.5, color=INK, fontweight="bold",
                va="center")
        for yy, (lab, col, m), e in zip(y, rows, entries):
            if e is None:
                ax.text(12, yy, "not defined", va="center", ha="center", fontsize=7, color=INK2, style="italic")
                continue
            v, n = e
            ax.plot(v, yy, m, ms=7 if m == "o" else 6, color=col, mec="white", mew=0.8, zorder=3)
            ax.text(v + 0.4, yy + 0.32, f"{v:.1f}" + (f" ({n} hands)" if n != nh else ""), fontsize=6.8, color=INK)
        ax.set_title(f"{F.SPLIT_LABEL[split]} ({nh} hands)", loc="left", fontsize=9)
        ax.set_xlim(5, 19)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [r[0] for r in rows])
    axes[0].set_ylim(-0.6, len(rows) - 0.1)
    fig.supxlabel("Contact error (mm), lower is better; shaded: better than GETyourKITE", fontsize=9, y=-0.03)
    heading(fig, "GETyourKITE beats every way of reusing KITE's decoder, except retraining it on 200k examples",
            "Offline contact error on unseen LEAP hands, four held-out test splits; GETyourKITE uses no data of the hand",
            y=0.93)
    foot(fig, GET_FOOT + " 'Decoder unchanged' needs all of LEAP's links, so it is not defined where links are missing.",
         y=-0.1)
    save(fig, "fig5_all_baselines")


# ---------------------------------------------------------------- Fig 6: task policy on KITE's hands
def fig6():
    tp = C.task_policy()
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
            ax.text(xi, max(v) + 2.5, f"{sum(v)}", ha="center", fontsize=7.8, color=INK,
                    fontweight="bold" if k != "kite" else None)
    ax.set_xticks(x, [xl[h] for h in hands])
    ax.set_ylabel("Task success (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.8)
    heading(fig, "With KITE's task policy, GETyourKITE nearly matches KITE on Allegro and beats it on Barrett",
            "Objects Placing driven by KITE's trained task policy; 3 policy seeds x 100 episodes; number = successes of 300",
            y=0.92)
    foot(fig, "GETyourKITE = our final decoder (RT-1 s0). On Wuji, a hand it was not trained on, KITE's own decoder "
              "stays ahead (240 vs 61-105).", y=-0.27)
    save(fig, "fig6_task_policy")


# ---------------------------------------------------------------- Fig 7: hands KITE has no decoder for
def fig7():
    tp = C.task_policy()
    groups = [("LEAP: nominal hand and 4 held-out variants", C.LEAP), ("Hand families new to us and to KITE", C.NH7)]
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
                ax.text(xi, np.mean(tp[h][k]) + 1.5, f"{sum(tp[h][k])}", ha="center", fontsize=6.6, color=INK)
        names = [{"leapnom": "nominal", "leapfs": "finger\nsubset", "leapjc": "joint\ncount", "leapgeo": "geometry",
                  "leapcomb": "combined"}.get(h, C.nice(h)) for h in hands]
        ax.set_xticks(x, names, fontsize=7.5)
        ax.set_title(g, loc="left", fontsize=9)
        ax.grid(axis="x", visible=False)
        ax.text(0.98, 0.95, "KITE: no decoder for these hands", transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, color=KITE)
    axes[0].set_ylabel("Task success (%)")
    axes[0].set_ylim(0, 75)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8)
    heading(fig, "GETyourKITE picks and places with 12 hands that KITE has no decoder for",
            "Objects Placing driven by KITE's trained task policy; 3 policy seeds x 100 episodes; number = successes of 300",
            y=0.92)
    foot(fig, "GETyourKITE = our final decoder (RT-1 s0), given only each hand's URDF. KITE would need a decoder "
              "trained on data of each hand.", y=-0.1)
    save(fig, "fig7_hands_without_kite")


if __name__ == "__main__":
    for f in (fig1, fig2, fig5, fig6, fig7):
        f()
