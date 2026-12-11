"""Report figures from the saved baseline / CF-3e / rollout results (PNG + PDF in docs/figures/presentation/).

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
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "presentation"
CLUSTER = ROOT / "outputs" / "leap_head" / "cluster_kite_code"
CF3E = [ROOT / "outputs" / f"cf3e_s{s}_kite_code" for s in range(3)]  # GETyourKITE, first version (near-goal training)
# GETyourKITE as shown in the offline figures: the current version (far-start fine-tuned), 3 seeds.
GET = [ROOT / "outputs" / "new_models" / "offline" / f"bnew_tail_s{s}" for s in range(3)]
NEW = ROOT / "outputs" / "new_models"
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
    return [json.loads((d / f"ours_{split}.json").read_text())["mean"]["ours_mm"] for d in GET]


def cf3e_hand(hand, split):
    vals = []
    for d in GET:
        rows = json.loads((d / f"ours_{split}.json").read_text())["per_hand"]
        vals.append(next(r["ours_mm"] for r in rows if r["hand"] == hand))
    return vals


def fig_offline_splits():
    """Zero-shot KITE baselines (B1, B2), B3 fine-tuned on 16k examples (3 hands per split, hatched), GETyourKITE
    (mean over all hands of the split; whisker = range over 3 seeds), and the upper bound B4 (KITE retrained on 200k
    examples of the test hand) as one dashed line: mean over all 12 B4 hands, band = range over those hands."""
    base = json.loads((CLUSTER / "b0-ds.baselines.json").read_text())["results"]
    b3 = defaultdict(list)
    for f in (CLUSTER / "b3").glob("*.json"):
        d = json.loads(f.read_text())
        if d["train_examples"] == 16000:
            b3[d["split"]].append(d["selected"]["contact_mm"])
    b4 = defaultdict(list)
    for f in (CLUSTER / "b4").glob("*/test.json"):
        d = json.loads(f.read_text())
        b4[d["split"]].append(d["test"]["contact_mm"])
    fig, ax = plt.subplots(figsize=(7.8, 3.3))
    x = np.arange(len(SPLITS))
    g = [cf3e_split(s) for s in SPLITS]
    rows = [("No movement", C_REF, [base[s]["no_movement"]["contact_mm"] for s in SPLITS], None, None),
            ("KITE B1, zero-shot", C_KITE, [base[s]["b1"]["contact_mm"] for s in SPLITS], None, None),
            ("KITE B2, zero-shot", "#7fb2ea", [base[s]["b2"]["contact_mm"] for s in SPLITS], None, None),
            ("KITE B3, fine-tuned (16k, 3 hands)", C_B4, [np.mean(b3[s]) for s in SPLITS], None, "////"),
            ("GETyourKITE, zero-shot", C_GET, [np.mean(v) for v in g],
             np.array([[np.mean(v) - min(v) for v in g], [max(v) - np.mean(v) for v in g]]), None)]
    allb4 = [v for vs in b4.values() for v in vs]
    ax.axhspan(min(allb4), max(allb4), color=C_B4, alpha=0.2, lw=0, zorder=2.5)
    ax.axhline(np.mean(allb4), color="#0d6e4c", lw=1.4, ls=(0, (4, 3)), zorder=2.6,
               label=f"KITE B4, retrained (200k): upper bound")
    w = 0.165
    for i, (label, color, vals, err, hatch) in enumerate(rows):
        bars = ax.bar(x + (i - 2) * w, vals, w * 0.9, color=color, label=label, yerr=err, hatch=hatch,
                      edgecolor="white" if hatch else None, linewidth=0,
                      error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3, color=INK2)
    ax.set_xticks(x, [f"{SPLIT_LABEL[s]}\n({base[s]['hands']} hands)" for s in SPLITS])
    ax.set_ylabel("Contact error (mm), lower is better")
    ax.set_ylim(0, 19)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.2), handlelength=1.5, columnspacing=1.0)
    ax.set_title("Unseen LEAP hands", loc="left", pad=36)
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
        ax.text(pos[2], get - 0.35, f"GETyourKITE zero-shot {get:.1f}", ha="center", va="top", fontsize=7, color=INK)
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
               plt.Line2D([], [], color=C_GET, lw=2, label="GETyourKITE, zero-shot, same hands")]
    fig.legend(handles=handles, loc="upper left", ncol=2, bbox_to_anchor=(0.06, 1.14))
    save(fig, "fig2_per_hand_adaptation")


def fig_all_baselines():
    """Every KITE baseline per split; CF-3e as one vertical line (mean over all hands of the split, 3 seeds).
    Rows marked with a hand count cover only part of the split (clamped: hands with all links; B3/B4: chosen hands)."""
    base = json.loads((CLUSTER / "b0-ds.baselines.json").read_text())["results"]
    per_hand = defaultdict(dict)  # (split, mode) -> hand -> mm
    for line in (CLUSTER / "b0-ds.baselines.hands.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "contact_mm" in r:
            per_hand[(r["split"], r["mode"])][r["hand"]] = r["contact_mm"]
    b3, b4 = defaultdict(dict), defaultdict(dict)
    for f in (CLUSTER / "b3").glob("*.json"):
        d = json.loads(f.read_text())
        if d["train_examples"] == 16000:
            b3[d["split"]][d["hand"]] = d["selected"]["contact_mm"]
    for f in (CLUSTER / "b4").glob("*/test.json"):
        d = json.loads(f.read_text())
        b4[d["split"]][d["hand"]] = d["test"]["contact_mm"]
    rows = [("No movement (start pose)", "ref"), ("Clamped: KITE head unchanged", "zs"),
            ("B1 sliced", "zs"), ("B2 rows reassigned", "zs"),
            ("B3 fine-tuned, 16k examples", "ad"), ("B4 retrained, 200k examples", "ad")]
    style = {"ref": (C_REF, "o"), "zs": (C_KITE, "o"), "ad": (C_B4, "D")}
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.2), sharey=True, sharex=True)
    y = np.arange(len(rows))[::-1]

    def mean_of(vals):
        return (np.mean(list(vals.values())), len(vals)) if vals else None

    for ax, split in zip(axes, SPLITS):
        nh = base[split]["hands"]
        entries = [(base[split]["no_movement"]["contact_mm"], nh), mean_of(per_hand[(split, "clamped")]),
                   (base[split]["b1"]["contact_mm"], nh), (base[split]["b2"]["contact_mm"], nh),
                   mean_of(b3[split]), mean_of(b4[split])]
        get = float(np.mean(cf3e_split(split)))
        ax.axvline(get, color=C_GET, lw=2, zorder=2)
        ax.text(get + 0.3, y[0] + 0.55, f"GETyourKITE {get:.1f}", ha="left", va="center", fontsize=7.5, color=INK, fontweight="bold")
        for yy, (label, kind), e in zip(y, rows, entries):
            color, marker = style[kind]
            if e is None:
                ax.text(12, yy, "not defined: links missing", va="center", ha="center", fontsize=7, color=INK2, style="italic", zorder=4,
                        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
                continue
            v, n = e
            ax.plot(v, yy, marker, ms=7 if marker == "o" else 6, color=color, mec="white", mew=0.8, zorder=3)
            txt = f"{v:.1f}" + (f" · {n} hand{'s' if n > 1 else ''}" if n != nh else "")
            ax.text(v + 0.45, yy + 0.3, txt, ha="left", va="center", fontsize=6.8, color=INK, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        ax.set_title(f"{SPLIT_LABEL[split]} ({nh} hands)", loc="left")
        ax.set_xlim(5, 19)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [r[0] for r in rows])
    axes[0].set_ylim(-0.6, len(rows) - 0.1)
    fig.supxlabel("Matched contact error (mm), lower is better", fontsize=9, y=-0.02)
    handles = [plt.Line2D([], [], color=C_GET, lw=2, label="GETyourKITE, zero-shot: mean over all hands of the split, 3 seeds"),
               plt.Line2D([], [], lw=0, marker="o", ms=7, color=C_KITE, mec="white", label="KITE head, zero-shot"),
               plt.Line2D([], [], lw=0, marker="D", ms=6, color=C_B4, mec="white", label="KITE head, trained on the test hand"),
               plt.Line2D([], [], lw=0, marker="o", ms=7, color=C_REF, mec="white", label="No movement")]
    fig.legend(handles=handles, loc="upper left", ncol=2, bbox_to_anchor=(0.14, 1.13))
    save(fig, "fig5_all_baselines")


# ---------------------------------------------------------------- slide figures (one results slide, 16:9)
SLIDE_RC = {"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11,
            "ytick.labelsize": 11, "legend.fontsize": 10.5}
SPLIT_HANDS = {"test_finger_subset": 36, "test_joint_count": 378, "test_geometry": 40, "test_combined": 216}


def leap_curves():
    """Per B3 hand: KITE head at 0 (B1), B3 1k/4k/16k, B4 200k; GETyourKITE per seed."""
    kite, split_of = defaultdict(dict), {}
    for f in (CLUSTER / "b3").glob("*.json"):
        d = json.loads(f.read_text())
        kite[d["hand"]][d["train_examples"]] = d["selected"]["contact_mm"]
        kite[d["hand"]][0] = d["curve"][0]["contact_mm"]
        kite[d["hand"]]["none"] = d["no_movement"]["contact_mm"]
        split_of[d["hand"]] = d["split"]
    for f in (CLUSTER / "b4").glob("*/test.json"):
        d = json.loads(f.read_text())
        kite[d["hand"]][200000] = d["test"]["contact_mm"]
    hands = sorted(kite)
    get = [np.mean([cf3e_hand(h, split_of[h])[i] for h in hands]) for i in range(len(GET))]
    return kite, hands, get


def fig_slide_data_efficiency():
    kite, hands, get_leap = leap_curves()
    sh = json.loads((NEW / "shadow" / "stage2" / "get_rows.json").read_text())["results"]["shadow"]["x1"]
    get_shadow = [sh[f"bnew_tail_s{i}"]["corr_mm"] for i in range(3)]
    k = {n: json.loads((NEW / "shadow" / "stage2" / f"kite_{n}.json").read_text())["results"]["x1"]["corr_mm"]
         for n in ("3b1", "b3_1000", "b3_4000", "b3_16000", "b4")}
    panels = [
        ("LEAP variants: 12 unseen hands", [0, 1000, 4000, 16000, 200000],
         [np.mean([kite[h][n] for h in hands]) for n in (0, 1000, 4000, 16000, 200000)],
         [(min(kite[h][n] for h in hands), max(kite[h][n] for h in hands)) for n in (0, 1000, 4000, 16000, 200000)],
         get_leap, np.mean([kite[h]["none"] for h in hands]), "200k", 2.5),
        ("Shadow hand: new to KITE and to us", [0, 1000, 4000, 16000, 190000],
         [k["3b1"], k["b3_1000"], k["b3_4000"], k["b3_16000"], k["b4"]], None,
         get_shadow, sh["no_movement"]["corr_mm"], "190k", 0.5),
    ]
    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
        for ax, (title, xs, ys, rng, get, nomove, lastlab, nmx) in zip(axes, panels):
            pos = np.arange(5)
            ax.axhline(nomove, color=C_REF, lw=1, ls=(0, (4, 3)))
            ax.text(nmx, nomove + 0.4, f"hand not moving: {nomove:.1f}", ha="center", va="bottom", fontsize=9.5, color=INK2)
            ax.axhspan(min(get), max(get), color=C_GET, alpha=0.25, lw=0)
            ax.axhline(np.mean(get), color=C_GET, lw=2.5)
            ax.text(0.05, np.mean(get) - 0.6, f"GETyourKITE, 0 examples: {np.mean(get):.1f} mm",
                    ha="left", va="top", fontsize=11, color=INK, fontweight="bold")
            if rng:
                lo = [y - r[0] for y, r in zip(ys, rng)]; hi = [r[1] - y for y, r in zip(ys, rng)]
                ax.errorbar(pos[:4], ys[:4], yerr=[lo[:4], hi[:4]], fmt="none", ecolor=C_KITE, elinewidth=1, capsize=3, alpha=0.6)
                ax.errorbar(pos[4], ys[4], yerr=[[lo[4]], [hi[4]]], fmt="none", ecolor=C_B4, elinewidth=1, capsize=3, alpha=0.8)
            ax.plot(pos[:4], ys[:4], "-o", color=C_KITE, lw=2.5, ms=8, mec="white", mew=1, zorder=3)
            ax.plot(pos[3:], ys[3:], ls=(0, (2, 2)), color=C_B4, lw=1.5)
            ax.plot(pos[4], ys[4], "D", color=C_B4, ms=9, mec="white", mew=1, zorder=4)
            for i, (x, y) in enumerate(zip(pos, ys)):
                if i == 4:
                    ax.text(x - 0.15, y - 0.4, f"{y:.1f}", fontsize=10, color=INK, ha="right", va="top")
                else:
                    ax.text(x + 0.12, y + 0.5, f"{y:.1f}", fontsize=10, color=INK, ha="left", va="bottom")
            ax.set_xticks(pos, ["0", "1k", "4k", "16k", lastlab])
            ax.set_xlim(-0.3, 4.4)
            ax.set_title(title, loc="left")
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("Contact error (mm), lower is better")
        axes[0].set_ylim(3, 33)
        fig.supxlabel("Training examples of the new hand", fontsize=12, y=0.04)
        handles = [plt.Line2D([], [], color=C_GET, lw=2.5, label="GETyourKITE: only the hand's URDF, no training (band: 3 seeds)"),
                   plt.Line2D([], [], color=C_KITE, lw=2.5, marker="o", ms=8, mec="white", label="KITE: head fine-tuned on the new hand"),
                   plt.Line2D([], [], color=C_B4, lw=0, marker="D", ms=9, mec="white", label="KITE: retrained on the new hand")]
        fig.legend(handles=handles, loc="upper left", ncol=2, bbox_to_anchor=(0.06, 1.1), frameon=False)
        fig.tight_layout(rect=(0, 0.02, 1, 0.97))
        save(fig, "slide1_data_efficiency")


def fig_slide_closed_loop():
    def live(row):
        d = json.loads((NEW / "barrett_mjlab100" / row / "analysis" / "summary.json").read_text())["overall"]
        return d["cf3e"]["successes"], d["kite"]["successes"]

    def offline(dirs):
        out = []
        for d in dirs:
            vals = [json.loads((d / f"ours_{sp}.json").read_text())["mean"]["ours_mm"] for sp in SPLITS]
            out.append(float(np.average(vals, weights=[SPLIT_HANDS[sp] for sp in SPLITS])))
        return out

    v1 = json.loads((ROOT / "outputs" / "barrett_mjlab100" / "analysis" / "summary.json").read_text())["overall"]
    kite = v1["kite"]["successes"]
    recA = [f"bnew_tail_s{i}" for i in range(3)]
    recB = [f"bw1_s{i}" for i in range(4)]
    groups = [("first version", [v1["cf3e"]["successes"]], offline(CF3E[:1]), "o"),
              ("far-start, recipe A", [live(r)[0] for r in recA], offline([NEW / "offline" / r for r in recA]), "s"),
              ("far-start, recipe B", [live(r)[0] for r in recB], offline([NEW / "offline" / r for r in recB]), "^")]
    with plt.rc_context(SLIDE_RC):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.32))
        ax = axes[0]
        ax.axhline(kite, color=C_KITE, lw=2.5)
        ax.text(-0.45, kite + 1.5, f"KITE {kite}/100", ha="left", va="bottom", fontsize=11, color=INK, fontweight="bold")
        rng = np.random.default_rng(0)
        for i, (lab, ys, _, m) in enumerate(groups):
            xs = i + rng.uniform(-0.12, 0.12, len(ys)) * (len(ys) > 1)
            ax.plot(xs, ys, m, ms=11, color=C_GET, mec="white", mew=1.2, zorder=3)
            for x, y in zip(xs, ys):
                ax.text(x + 0.16, y, f"{y}", va="center", fontsize=10, color=INK)
        ax.set_xticks(range(3), ["first\nversion", "far-start\nrecipe A", "far-start\nrecipe B"])
        ax.set_xlim(-0.5, 2.6)
        ax.set_ylim(-4, 100)
        ax.set_ylabel("Successful episodes out of 100")
        ax.set_title("Simulator: Barrett picks and places objects\n(one dot per GETyourKITE seed)", loc="left")
        ax.grid(axis="x", visible=False)
        ax = axes[1]
        for lab, ys, xs, m in groups:
            ax.plot(xs[:len(ys)], ys, m, ms=11, color=C_GET, mec="white", mew=1.2, label=f"GETyourKITE, {lab}", alpha=0.95)
        ax.axhline(kite, color=C_KITE, lw=2.5)
        ax.text(8.1, kite + 1.5, "KITE", ha="left", va="bottom", fontsize=10.5, color=INK2)
        ax.set_xlim(8.0, 10.4)
        ax.set_xlabel("Offline error, unseen LEAP hands (mm)")
        ax.set_ylabel("Successful episodes out of 100")
        ax.set_ylim(-4, 100)
        ax.set_title("Limitation: offline accuracy does not\npredict task success", loc="left")
        ax.grid(axis="x", visible=True)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), frameon=False, fontsize=10)
        fig.tight_layout()
        save(fig, "slide2_closed_loop")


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
        for di, (d, color, label) in enumerate((("kite", C_KITE, "KITE decoder"), ("cf3e", C_GET, "GETyourKITE, first version"))):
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
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.42))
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
        ax.text((t[i0] + t[i1]) / 2, 0.03, "fingers\nclosing", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK2)
    for d, color, label in (("kite", C_KITE, "KITE decoder"), ("cf3e", C_GET, "GETyourKITE, first version")):
        a = np.array([by[d][i] for i in range(120)])
        q25, med, q75 = np.percentile(a, [25, 50, 75], axis=1)
        ax.fill_between(t, q25, q75, color=color, alpha=0.18, lw=0)
        ax.plot(t, med, color=color, lw=2, label=f"{label}, median and IQR")
    ax.set_yscale("log")
    ax.set_yticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Time in episode (s)")
    ax.set_ylabel("Recorded contacts to hand surface (mm)")
    ax.set_xlim(0, t[-1])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    ax.set_title("(a) Distance from the recorded contacts to the hand", loc="left", pad=22)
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
    ax.set_title("(b) Success per object", loc="left", pad=22)
    save(fig, "fig4_rollout_tracking")


if __name__ == "__main__":
    fig_offline_splits()
    fig_adaptation()
    fig_all_baselines()
    fig_slide_data_efficiency()
    fig_slide_closed_loop()
    fig_rollout_detail(fig_closed_loop())
