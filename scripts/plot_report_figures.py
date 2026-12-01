"""Report figures from the saved baseline / CF-3e / rollout results (PNG + PDF in docs/figures/).

    python scripts/plot_report_figures.py                 # offline figures (+ rollout figures if present)

Inputs (all JSON/CSV already on disk, nothing is recomputed):
  outputs/leap_head/cluster_kite_code/   b0-ds.baselines.json, b3/*.json, b4/*/test.json  (cluster, kite_code)
  outputs/cf3e_s{0,1,2}_kite_code/       ours_<split>.json (CF-3e scored with our contact metric)
  outputs/barrett_mjlab100/analysis/     episodes.csv, per_step.csv (100-episode Barrett rollouts, mjlab)
Janice's 12-episode Mac result (raw backend) is typed in from docs/BARRETT_DEV12.md (branch cf3e-evaluation).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
CLUSTER = ROOT / "outputs" / "leap_head" / "cluster_kite_code"
CF3E = [ROOT / "outputs" / f"cf3e_s{s}_kite_code" for s in range(3)]
ROLL = ROOT / "outputs" / "barrett_mjlab100" / "analysis"

SPLITS = ["test_finger_subset", "test_joint_count", "test_geometry", "test_combined"]
SPLIT_LABEL = {"test_finger_subset": "Finger subset", "test_joint_count": "Joint count",
               "test_geometry": "Geometry", "test_combined": "Combined"}
# One colour per method across every figure (validated categorical slots 1-3; grey = reference).
C_KITE, C_GET, C_B4, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.8, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 100, "savefig.dpi": 220,
    "savefig.bbox": "tight", "savefig.facecolor": "white", "pdf.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def cf3e_split(split):
    """Example-weighted mean over the split, per seed."""
    return [json.loads((d / f"ours_{split}.json").read_text())["mean"]["ours_mm"] for d in CF3E]


def cf3e_hand(hand, split):
    vals = []
    for d in CF3E:
        rows = json.loads((d / f"ours_{split}.json").read_text())["per_hand"]
        vals.append(next(r["ours_mm"] for r in rows if r["hand"] == hand))
    return vals


def fig_offline_splits():
    base = json.loads((CLUSTER / "b0-ds.baselines.json").read_text())["results"]
    nominal = json.loads((CLUSTER / "b0-ds.g4.json").read_text()) if (CLUSTER / "b0-ds.g4.json").exists() else None
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    x = np.arange(len(SPLITS))
    w = 0.26
    rows = [("No movement (start pose)", C_REF, [base[s]["no_movement"]["contact_mm"] for s in SPLITS], None),
            ("KITE head, zero-shot (B1)", C_KITE, [base[s]["b1"]["contact_mm"] for s in SPLITS], None)]
    g = [cf3e_split(s) for s in SPLITS]
    rows.append(("CF-3e (GET), zero-shot, 3 seeds", C_GET, [np.mean(v) for v in g],
                 np.array([[np.mean(v) - min(v) for v in g], [max(v) - np.mean(v) for v in g]])))
    for i, (label, color, vals, err) in enumerate(rows):
        bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=color, label=label, yerr=err,
                      error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ref = 6.63
    ax.axhline(ref, color=INK2, lw=0.9, ls=(0, (4, 3)), label=f"KITE head on the nominal hand it was trained for (B0), {ref:.2f} mm")
    ax.set_xticks(x, [f"{SPLIT_LABEL[s]}\n({base[s]['hands']} hands)" for s in SPLITS])
    ax.set_ylabel("Matched contact error (mm), lower is better")
    ax.set_ylim(0, 20)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.2), handlelength=1.6, columnspacing=1.2)
    ax.set_title("Unseen LEAP-family hands: one decoder call from a near-goal start", loc="left", pad=40)
    save(fig, "fig1_offline_test_splits")


def fig_adaptation():
    b3 = defaultdict(dict)
    split_of = {}
    for f in sorted((CLUSTER / "b3").glob("*.json")):
        d = json.loads(f.read_text())
        b3[d["hand"]][d["train_examples"]] = d["selected"]["contact_mm"]
        b3[d["hand"]][0] = d["curve"][0]["contact_mm"]
        split_of[d["hand"]] = d["split"]
    b4 = {}
    for f in (CLUSTER / "b4").glob("*/test.json"):
        d = json.loads(f.read_text())
        b4[d["hand"]] = d["test"]["contact_mm"]
    xs = [0, 1000, 4000, 16000, 200000]
    xlab = ["0\n(zero-shot)", "1k", "4k", "16k", "200k"]
    pos = np.arange(len(xs))
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.0), sharey=True)
    for ax, split in zip(axes, SPLITS):
        hands = sorted(h for h in b3 if split_of[h] == split)
        kite_mean = [np.mean([b3[h][n] for h in hands]) for n in xs[:4]]
        for h in hands:
            ax.plot(pos[:4], [b3[h][n] for n in xs[:4]], color=C_KITE, lw=0.8, alpha=0.35)
            ys = [b4[h]] if h in b4 else []
            if ys:
                ax.plot([pos[3], pos[4]], [b3[h][16000], b4[h]], color=C_B4, lw=0.8, ls=(0, (2, 2)))
                ax.plot(pos[4], b4[h], "D", ms=5, color=C_B4, mec="white", mew=0.8, zorder=4)
        ax.plot(pos[:4], kite_mean, "-o", color=C_KITE, lw=2, ms=5, mec="white", mew=0.8, zorder=3)
        get = np.mean([np.mean(cf3e_hand(h, split)) for h in hands])
        ax.axhline(get, color=C_GET, lw=2)
        ax.text(pos[2], get - 0.35, f"CF-3e zero-shot {get:.1f}", ha="center", va="top", fontsize=7, color=INK)
        ax.set_xticks(pos, xlab, fontsize=7.5)
        ax.set_xlim(-0.3, pos[-1] + 0.3)
        ax.set_title(SPLIT_LABEL[split], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Matched contact error (mm)")
    axes[0].set_ylim(5, 19)
    fig.supxlabel("Training examples of the target hand (KITE head fine-tuned or retrained)", fontsize=9, y=-0.04)
    handles = [plt.Line2D([], [], color=C_KITE, lw=2, marker="o", ms=5, mec="white", label="KITE head: B1 at 0, then fine-tuned (B3), mean of 3 hands"),
               plt.Line2D([], [], color=C_KITE, lw=0.8, alpha=0.35, label="single hand"),
               plt.Line2D([], [], color=C_B4, lw=0, marker="D", ms=5, mec="white", label="KITE head retrained, 200k examples (B4)"),
               plt.Line2D([], [], color=C_GET, lw=2, label="CF-3e (GET), zero-shot, same hands")]
    fig.legend(handles=handles, loc="upper left", ncol=2, bbox_to_anchor=(0.06, 1.14))
    save(fig, "fig2_per_hand_adaptation")


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def fig_closed_loop():
    groups = [("raw backend, CPU\n12 episodes (Janice)", {"kite": (8, 12), "cf3e": (0, 12)})]
    eps = ROLL / "episodes.csv"
    rows = read_csv(eps) if eps.exists() else []
    if rows:
        n = len(rows) // 2
        groups.append((f"mjlab backend, GPU\n{n} episodes (Simon)",
                       {d: (sum(r["success"] == "True" for r in rows if r["decoder"] == d), n) for d in ("kite", "cf3e")}))
    fig, ax = plt.subplots(figsize=(4.6 if len(groups) > 1 else 3.2, 3.0))
    w = 0.36
    for gi, (_, res) in enumerate(groups):
        for di, (d, color, label) in enumerate((("kite", C_KITE, "KITE decoder"), ("cf3e", C_GET, "CF-3e (GET)"))):
            k, n = res[d]
            lo, hi = wilson(k, n)
            p = k / n
            xpos = gi + (di - 0.5) * w
            ax.bar(xpos, 100 * p, w * 0.92, color=color, label=label if gi == 0 else None)
            ax.errorbar(xpos, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color=INK, lw=0.8, capsize=2)
            ax.text(xpos, 100 * hi + 2, f"{k}/{n}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=8)
    ax.set_ylabel("Task success (%), 95 % Wilson interval")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Barrett Objects Placing, recorded intents,\none decoder call per control step", loc="left")
    save(fig, "fig3_closed_loop_success")
    return rows


def fig_rollout_detail(rows):
    steps_path = ROLL / "per_step.csv"
    if not rows or not steps_path.exists():
        return
    steps = read_csv(steps_path)
    # (a) contact distance over the episode
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.1), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    by = defaultdict(lambda: defaultdict(list))
    phase = defaultdict(list)
    for r in steps:
        by[r["decoder"]][int(r["step"])].append(float(r["contact_distance_mm"]))
        if r["decoder"] == "kite":
            phase[int(r["step"])].append(int(r["phase"]))
    t = np.arange(120) * 0.05
    # shade the closing phase (phase 2) where most episodes are in it
    close = np.array([np.mean(np.array(phase[i]) == 2) > 0.5 for i in range(120)])
    if close.any():
        i0, i1 = np.where(close)[0][[0, -1]]
        ax.axvspan(t[i0], t[i1], color=GRID, alpha=0.6, lw=0)
        ax.text((t[i0] + t[i1]) / 2, 0.97, "closing", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color=INK2)
    for d, color, label in (("kite", C_KITE, "KITE decoder"), ("cf3e", C_GET, "CF-3e (GET)")):
        a = np.array([by[d][i] for i in range(120)])
        q25, med, q75 = np.percentile(a, [25, 50, 75], axis=1)
        ax.fill_between(t, q25, q75, color=color, alpha=0.18, lw=0)
        ax.plot(t, med, color=color, lw=2, label=f"{label}, median and IQR")
    ax.set_yscale("log")
    ax.set_xlabel("Time in episode (s)")
    ax.set_ylabel("Recorded contacts to hand surface (mm)")
    ax.set_xlim(0, t[-1])
    ax.legend(loc="upper left")
    ax.set_title("(a) Distance from the recorded contacts to the hand", loc="left")
    # (b) success per object
    ax = axes[1]
    objs = list(dict.fromkeys(r["object"] for r in rows))
    y = np.arange(len(objs))
    h = 0.38
    for di, (d, color) in enumerate((("kite", C_KITE), ("cf3e", C_GET))):
        vals, ns = [], []
        for o in objs:
            sub = [r for r in rows if r["object"] == o and r["decoder"] == d]
            vals.append(100 * np.mean([r["success"] == "True" for r in sub]))
            ns.append(len(sub))
        ax.barh(y + (di - 0.5) * h, vals, h * 0.92, color=color)
        for yy, v, n in zip(y + (di - 0.5) * h, vals, ns):
            ax.text(v + 1.5, yy, f"{round(v * n / 100)}/{n}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [o.split("_", 1)[1].replace("_", " ") for o in objs])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Task success (%)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_title("(b) Success per object", loc="left")
    save(fig, "fig4_rollout_tracking")


if __name__ == "__main__":
    fig_offline_splits()
    fig_adaptation()
    fig_rollout_detail(fig_closed_loop())
