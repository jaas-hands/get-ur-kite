"""Candidate result figures for the report (PNG + PDF in docs/figures/final/candidates/). Nothing is recomputed: every number
comes from a committed readout.

    python scripts/plot_result_candidates.py

Inputs
  outputs/report_data/*.json        readouts from branch eval/new-models (docs/*.json), extracted with git show
  outputs/report_data/leap_live_readout.md   (paired variant-minus-nominal table, Newcombe 95 %)
  outputs/task_policy_cluster/{barrett,wuji,allegro}_readout.json, grasp_tests/*.json, nh_readout_final.json,
  leap/leap_readout.json            task-policy readouts (policy/interaction)

Two settings are kept apart in every figure:
  recorded intents  the decoder follows KITE's recorded Oracle-Intent episode (no task policy)
  task policy       KITE's trained task policy produces the intents live
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "final" / "candidates"
RD = ROOT / "outputs" / "report_data"
TP = ROOT / "outputs" / "task_policy_cluster"

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# Decoder identity: colour (validated all-pairs for the 4 hues) + marker shape, so identity never rests on colour.
DEC = {
    "kite": dict(label="KITE (per-hand decoder)", c="#2a78d6", m="s"),
    "cf3e": dict(label="CF-3e (first GET version)", c="#8a8984", m="X"),
    "bnew": dict(label="B-new + tail", c="#eb6834", m="o"),
    "bw1": dict(label="BW-1", c="#00a888", m="^"),
    "rt1": dict(label="RT-1", c="#a0306a", m="D"),
    "rt1x3": dict(label="RT-1, 3 calls per step", c="#a0306a", m="D", hollow=True),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.8, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 100, "savefig.dpi": 220,
    "savefig.bbox": "tight", "savefig.facecolor": "white", "pdf.fonttype": 42,
})

LEAP = ["leapnom", "leapfs", "leapjc", "leapgeo", "leapcomb"]
LEAP_LABEL = {"leapnom": "LEAP", "leapfs": "LEAP: finger subset", "leapjc": "LEAP: joint count",
              "leapgeo": "LEAP: geometry", "leapcomb": "LEAP: combined"}
KITE_HANDS = ["barrett", "wuji", "allegro"]
NH7 = ["inspire", "aero", "ability", "xhand", "schunk", "metahand", "sharpa"]
NH5 = ["inspire", "aero", "sharpa", "metahand", "schunk"]


def nice(h):
    return LEAP_LABEL.get(h, {"xhand": "XHand", "metahand": "MetaHand"}.get(h, h.capitalize()))


def jl(p):
    return json.loads(Path(p).read_text())


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def dot(ax, x, y, key, size=42, **kw):
    d = DEC[key]
    face = "white" if d.get("hollow") else d["c"]
    ax.scatter(x, y, s=size, marker=d["m"], facecolor=face, edgecolor=d["c"] if d.get("hollow") else "white",
               linewidth=1.3 if d.get("hollow") else 0.8, zorder=4, **kw)


def legend_handles(keys):
    out = []
    for k in keys:
        d = DEC[k]
        out.append(Line2D([], [], ls="", marker=d["m"], ms=7, mfc="white" if d.get("hollow") else d["c"],
                          mec=d["c"], mew=1.3, label=d["label"]))
    return out


# ---------------------------------------------------------------- task-policy data (successes / 100, per seed)
def task_policy():
    """{hand: {row: [s1, s2, s3]}}; rows kite, cf3e, bnew, bw1, rt1, rt1x3."""
    res = {}
    rt = jl(TP / "grasp_tests" / "rt1_readout.json")
    for h in KITE_HANDS:
        d = jl(TP / f"{h}_readout.json")
        g = lambda r: [d[f"{r}/s{s}"]["successes"] for s in (1, 2, 3)]
        res[h] = {"kite": g("kite"), "cf3e": g("cf3e_s0"), "bnew": g("bnew_tail_s1"), "bw1": g("bw1_s3"),
                  "rt1": [rt[h][f"seed_{s}"]["rt1_s0"]["successes"] for s in (1, 2, 3)],
                  "rt1x3": [rt[h][f"seed_{s}"]["calls3_rt1_s0"]["successes"] for s in (1, 2, 3)]}
    lp = jl(TP / "leap" / "leap_readout.json")
    for h in LEAP:
        g = lambda r: [lp[h][f"seed_{s}"][r]["successes"] for s in (1, 2, 3)]
        res[h] = {"cf3e": g("cf3e_s0"), "bnew": g("bnew_tail_s1"), "bw1": g("bw1_s2"), "rt1": g("rt1_s0"),
                  "rt1x3": g("rt1_s0_calls3")}
    nh = jl(TP / "nh_readout_final.json")
    for h in NH7:
        g = lambda r: [nh[h][f"seed_{s}"][r]["successes"] for s in (1, 2, 3)]
        res[h] = {"bnew": g("bnew_tail_s1"), "bw1": g("bw1_s3"), "rt1": g("rt1_s0"), "rt1x3": g("rt1_s0_calls3")}
    return res


# ---------------------------------------------------------------- A: offline accuracy vs closed-loop success
def fig_a_offline_vs_live():
    rt = jl(RD / "rt1_readout.json")
    md = (ROOT / "outputs" / "report_data" / "rt1_readout.md").read_text()
    # Part A (val mm) and Part B (Barrett /100) tables of docs/rt1_readout.md
    val = {m.group(1): float(m.group(2)) for m in re.finditer(r"^\| (\w+) \| [0-9a-f]{16} \| ([\d.]+) \|", md, re.M)}
    live = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\| (\w+) \| (\d+)/100 \|", md, re.M)}
    sh = jl(RD / "nh2_shadow_readout.json")["rows"]
    fam = lambda r: {"cf3e": "cf3e", "bnew": "bnew", "bw1": "bw1", "rt1": "rt1"}[r.split("_")[0]]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), gridspec_kw=dict(wspace=0.32))
    ax = axes[0]
    for r, y in live.items():
        if r == "kite" or r not in val:
            continue
        dot(ax, val[r], y, fam(r), size=48)
    ax.axhline(live["kite"], color=DEC["kite"]["c"], lw=1.3, ls=(0, (4, 3)))
    ax.text(8.22, live["kite"] + 2.5, f"KITE {live['kite']}/100", color=INK2, fontsize=7.5, ha="left")
    ax.set_xlabel("Offline contact error on held-out LEAP hands (mm)\nlower is better")
    ax.set_ylabel("Barrett successes / 100\n(recorded intents, 1 call per step)")
    ax.set_ylim(-4, 100)
    ax.set_title("a  Barrett: worse offline, better closed loop", loc="left")
    ax = axes[1]
    for r, d in sh.items():
        dot(ax, d["offline_corr_mm"], d["ok"], fam(r), size=48)
    ax.set_xlabel("Offline contact error on Shadow (mm)")
    ax.set_ylabel("Shadow successes / 100 (recorded intents)")
    ax.set_ylim(-4, 100)
    ax.set_title("b  Shadow: every decoder fails", loc="left")
    fig.legend(handles=legend_handles(["kite", "cf3e", "bnew", "bw1", "rt1"]), loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.07), handletextpad=0.3, columnspacing=1.1)
    for ax in axes:
        ax.grid(axis="x", visible=False)
    save(fig, "cand_a_offline_vs_closed_loop")


# ---------------------------------------------------------------- B: recorded intents, every hand family
def fig_b_recorded_ladder():
    ll = jl(RD / "leap_live_readout.json")["hands"]
    nh = jl(RD / "nh2_readout.json")
    sh = jl(RD / "nh2_shadow_readout.json")["rows"]
    rows = []  # (group, hand label, {dec: ok})
    for h in LEAP:
        d = ll[h]
        rows.append(("LEAP family\n(fresh set s13000000)", nice(h),
                     {"cf3e": d["cf3e_s0"]["ok"], "bnew": d["bnew_tail_s1"]["ok"], "bw1": d["bw1_s2"]["ok"],
                      "rt1": d["rt1_s0"]["ok"]}))
    for h in ["barrett", "wuji", "allegro"]:
        b = nh["partB"]
        rows.append(("KITE's hands\n(fresh set s11000000)", nice(h),
                     {"kite": b["kite"][h]["ok"], "cf3e": b["cf3e_s0"][h]["ok"], "bnew": b["bnew_tail_s1"][h]["ok"],
                      "bw1": b["bw1_s2"][h]["ok"]}))
    for h in NH5:
        a = nh["partA"]
        rows.append(("New hand families\n(fresh set s11000000)", nice(h),
                     {"cf3e": a["cf3e_s0"][h]["ok"], "bnew": a["bnew_tail_s1"][h]["ok"], "bw1": a["bw1_s2"][h]["ok"]}))
    rows.append(("Shadow", "Shadow", {"cf3e": sh["cf3e_s0"]["ok"], "bnew": sh["bnew_tail_s1"]["ok"],
                                      "bw1": sh["bw1_s2"]["ok"]}))
    fig, ax = plt.subplots(figsize=(6.6, 6.4))
    y = 0
    yt, yl, prev = [], [], None
    for g, lab, vals in rows:
        if prev is not None and g != prev:
            y += 0.8
            ax.axhline(-(y - 0.4), color=GRID, lw=0.9)
        if g != prev:
            ax.text(103, -y, g, fontsize=7.5, color=INK2, va="top", ha="left")
        prev = g
        ax.plot([min(vals.values()), max(vals.values())], [-y, -y], color=GRID, lw=2.2, zorder=1)
        for k, v in vals.items():
            dot(ax, v, -y, k)
        yt.append(-y), yl.append(lab)
        y += 1
    ax.set_yticks(yt, yl)
    ax.set_xlim(-2, 100)
    ax.set_xlabel("Successes / 100 episodes (recorded intents, 1 call per step)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID)
    ax.legend(handles=legend_handles(["kite", "cf3e", "bnew", "bw1", "rt1"]), loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, 1.1), handletextpad=0.3)
    ax.set_title("Closed loop on every hand family, from the training family outwards", loc="left", pad=40)
    save(fig, "cand_b_recorded_all_hands")


# ---------------------------------------------------------------- C: task policy, every hand
def fig_c_task_policy_all():
    tp = task_policy()
    groups = [("KITE's hands", KITE_HANDS), ("LEAP family", LEAP), ("7 new hand families", NH7)]
    keys = ["kite", "cf3e", "bnew", "bw1", "rt1", "rt1x3"]
    fig, ax = plt.subplots(figsize=(6.8, 7.0))
    y, yt, yl = 0, [], []
    for gi, (g, hands) in enumerate(groups):
        if gi:
            y += 0.8
            ax.axhline(-(y - 0.4), color=GRID, lw=0.9)
        ax.text(101, -y, g, fontsize=7.5, color=INK2, va="top")
        for h in hands:
            vals = tp[h]
            means = {k: np.mean(v) for k, v in vals.items()}
            ax.plot([min(means.values()), max(means.values())], [-y, -y], color=GRID, lw=2.2, zorder=1)
            for k in keys:
                if k in vals:
                    v = vals[k]
                    ax.plot([min(v), max(v)], [-y, -y], color=DEC[k]["c"], lw=1.0, alpha=0.6, zorder=2)
                    dot(ax, means[k], -y, k)
            yt.append(-y), yl.append(nice(h))
            y += 1
    ax.set_yticks(yt, yl)
    ax.set_xlim(-2, 100)
    ax.set_xlabel("Successes / 100 under KITE's task policy (mean of 3 seeds; line = seed range)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID)
    ax.legend(handles=legend_handles(keys), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08),
              handletextpad=0.3)
    ax.set_title("Objects Placing with KITE's task policy, 15 hands", loc="left", pad=40)
    fig.text(0.01, -0.01, "BW-1 is seed 3 on KITE's and the new hands, seed 2 on LEAP (as run). KITE has no decoder "
             "for hands outside its own three.", fontsize=6.8, color=INK2)
    save(fig, "cand_c_task_policy_all_hands")


# ---------------------------------------------------------------- D: 1 call vs 3 calls per step (RT-1)
def fig_d_calls3():
    tp = task_policy()
    hands = KITE_HANDS + LEAP + NH7
    d = sorted(((np.mean(tp[h]["rt1x3"]) - np.mean(tp[h]["rt1"]), h) for h in hands))
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for i, (_, h) in enumerate(d):
        a, b = np.mean(tp[h]["rt1"]), np.mean(tp[h]["rt1x3"])
        ax.annotate("", xy=(b, i), xytext=(a, i),
                    arrowprops=dict(arrowstyle="-|>", color=DEC["rt1"]["c"], lw=1.4, mutation_scale=9))
        dot(ax, a, i, "rt1", size=30)
        if "kite" in tp[h]:
            dot(ax, np.mean(tp[h]["kite"]), i, "kite", size=30)
        ax.text(101, i, f"{b - a:+.0f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(d)), [nice(h) for _, h in d])
    ax.set_xlim(-2, 100)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID)
    ax.set_xlabel("Successes / 100 under KITE's task policy (mean of 3 seeds)")
    ax.legend(handles=legend_handles(["rt1", "kite"]) +
              [Line2D([], [], color=DEC["rt1"]["c"], marker=r"$\rightarrow$", ls="", ms=10,
                      label="arrow head: 3 calls per step")],
              loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1), handletextpad=0.3)
    ax.set_title("Three decoder calls per step (RT-1 s0): change per hand", loc="left", pad=30)
    save(fig, "cand_d_three_calls_per_step")


# ---------------------------------------------------------------- E: decoder versions on KITE's hands
def fig_e_versions():
    tp = task_policy()
    keys = ["cf3e", "bnew", "bw1", "rt1", "rt1x3"]
    labels = ["CF-3e", "B-new\n+ tail", "BW-1", "RT-1", "RT-1\n3 calls"]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, h in zip(axes, KITE_HANDS):
        k = tp[h]["kite"]
        ax.axhspan(min(k), max(k), color=DEC["kite"]["c"], alpha=0.15, lw=0)
        ax.axhline(np.mean(k), color=DEC["kite"]["c"], lw=1.3, ls=(0, (4, 3)))
        ax.text(len(keys) - 0.6, np.mean(k) + 3, "KITE", color=INK2, fontsize=7.5, ha="right")
        ax.plot(range(len(keys)), [np.mean(tp[h][c]) for c in keys], color=INK2, lw=1, zorder=2)
        for i, c in enumerate(keys):
            for s in tp[h][c]:
                ax.scatter(i, s, s=9, color=DEC[c]["c"], alpha=0.5, lw=0, zorder=3)
            dot(ax, i, np.mean(tp[h][c]), c, size=46)
        ax.set_xticks(range(len(keys)), labels, fontsize=7.5)
        ax.set_title(nice(h), loc="left")
        ax.set_ylim(-3, 103)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Successes / 100, task policy\n(large = mean, small = each seed)")
    fig.suptitle("Each decoder version on KITE's own hands", x=0.125, ha="left", y=1.04, fontsize=10)
    save(fig, "cand_e_decoder_versions_kite_hands")


# ---------------------------------------------------------------- F: LEAP robustness, variant minus nominal
def fig_f_leap_forest():
    md = (RD / "leap_live_readout.md").read_text()
    sec = md.split("## Paired difference")[1].split("##")[0]
    rows = {}
    for m in re.finditer(r"^\| (leap\w+) \| (.+) \|$", sec, re.M):
        cells = [c.strip() for c in m.group(2).split("|")]
        rows[m.group(1)] = [tuple(float(x) for x in re.match(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]",
                                                              c).groups()) for c in cells]
    keys = ["cf3e", "bnew", "bw1", "rt1"]
    named = {"cf3e", "bw1"}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y, yt, yl = 0, [], []
    for v in ["leapfs", "leapjc", "leapgeo", "leapcomb"]:
        for j, k in enumerate(keys):
            est, lo, hi = rows[v][j]
            ax.plot([lo, hi], [-y, -y], color=DEC[k]["c"], lw=1.6, zorder=2)
            dot(ax, est, -y, k, size=36)
            y += 1
        yt.append(-(y - 2.5)), yl.append(nice(v).replace("LEAP: ", ""))
        y += 0.7
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(yt, yl)
    ax.set_xlim(-42, 42)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True, color=GRID)
    ax.set_xlabel("Variant minus nominal LEAP hand (percentage points, paired, 95 % CI)")
    ax.legend(handles=legend_handles(keys), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12),
              handletextpad=0.3)
    ax.set_title("Held-out LEAP variants vs the nominal hand (recorded intents, s13000000)", loc="left", pad=30)
    fig.text(0.01, -0.03, "Tested in advance: CF-3e s0 and BW-1 s2 (no clear drop on any variant). B-new + tail s1 and "
             "RT-1 s0 are descriptive.", fontsize=7, color=INK2)
    save(fig, "cand_f_leap_variants_vs_nominal")


# ---------------------------------------------------------------- G: which part fails? KITE's fingers / wrist
def fig_g_component_swap():
    v = jl(TP / "grasp_tests" / "grasp_tests_variants.json")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.08))
    shades = [("", "ours", 1.0), ("kwrist_", "ours + KITE's wrist", 0.55), ("kfingers_", "ours + KITE's fingers", 0.3)]
    for ax, (row, key) in zip(axes, [("bnew_tail_s1", "bnew"), ("bw1_s3", "bw1")]):
        x = np.arange(3)
        for i, (pre, lab, a) in enumerate(shades):
            vals = [v[h][pre + row]["successes"] for h in KITE_HANDS]
            ax.bar(x + (i - 1) * 0.26, vals, 0.24, color=DEC[key]["c"], alpha=a, label=lab, lw=0)
            for xi, val in zip(x + (i - 1) * 0.26, vals):
                ax.text(xi, val + 1.5, str(val), ha="center", fontsize=6.5, color=INK2)
        for xi, h in zip(x, KITE_HANDS):
            ax.plot([xi - 0.42, xi + 0.42], [v[h]["kite"]["successes"]] * 2, color=DEC["kite"]["c"], lw=1.6,
                    ls=(0, (4, 2)))
        ax.set_xticks(x, [nice(h) for h in KITE_HANDS])
        ax.set_title(DEC[key]["label"], loc="left")
        ax.set_ylim(0, 122)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=7, ncol=2, bbox_to_anchor=(0, 1.0), handles=ax.get_legend_handles_labels()[0]
                  + [Line2D([], [], color=DEC["kite"]["c"], ls=(0, (4, 2)), label="KITE alone")])
    axes[0].set_ylabel("Successes / 100, task policy (seed 2)")
    fig.suptitle("Which part of our output costs the episode? Replace it with KITE's", x=0.125, ha="left",
                 y=1.03, fontsize=10)
    save(fig, "cand_g_component_swap")


# ---------------------------------------------------------------- H: where runs fail (stage reached)
STAGES = ["contact", "grasp", "lift", "carry", "late"]  # "late": reached carry but failed KITE's success rule


def parse_stages(md):
    out, hand = {}, None
    for line in md.splitlines():
        m = re.match(r"^###? (\w+)\s*$", line)
        if m:
            hand = m.group(1)
        m = re.match(r"^\| (\w+) \| \d+ \| \d+/\d+ \([\d.]+%\) \| \[[\d., ]+\] \| ([\d/]+); (\d+) \|", line)
        if m and hand:
            out.setdefault(hand, {})[m.group(1)] = [int(x) for x in m.group(2).split("/")] + [int(m.group(3))]
    return out


def fig_h_failure_stages():
    leap = parse_stages((RD / "leap_live_readout.md").read_text())
    sh = parse_stages((RD / "nh2_shadow_readout.md").read_text())
    nh = parse_stages((RD / "nh2_readout.md").read_text())
    rows = []
    for h in ["barrett", "wuji", "allegro"]:
        for r, k in [("kite", "kite"), ("cf3e_s0", "cf3e"), ("bnew_tail_s1", "bnew"), ("bw1_s2", "bw1")]:
            if r in nh.get(h, {}):
                rows.append((nice(h), k, nh[h][r]))
    for r, k in [("cf3e_s0", "cf3e"), ("bnew_tail_s1", "bnew"), ("bw1_s2", "bw1"), ("rt1_s0", "rt1")]:
        rows.append(("LEAP", k, leap["leapnom"][r]))
    for r, k in [("cf3e_s0", "cf3e"), ("bnew_tail_s1", "bnew"), ("bw1_s2", "bw1")]:
        rows.append(("Shadow", k, sh.get("shadow", next(iter(sh.values())))[r]))
    cols = ["#e4e3df", "#c4c3bd", "#9b9a94", "#6f6e69", "#44433f", "#0aac23"]  # failures: light->dark by stage; success: status good
    names = ["never touched", "touched, no grasp", "grasped, no lift", "lifted, no carry",
             "carried, not placed", "success"]
    fig, ax = plt.subplots(figsize=(7.2, 0.27 * len(rows) + 1.4))
    prev = None
    for i, (h, k, st) in enumerate(rows):
        left = 0
        for j, n in enumerate(st):
            ax.barh(-i, n, left=left, color=cols[j], height=0.78, edgecolor="white", lw=1,
                    label=names[j] if i == 0 else None)
            left += n
        if h != prev and i:
            ax.axhline(-i + 0.5, color=INK2, lw=0.6)
        prev = h
    ax.set_yticks([-i for i in range(len(rows))], [f"{h} · {DEC[k]['label'].split(' (')[0]}" for h, k, _ in rows],
                  fontsize=7.5)
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Episodes (of 100) by the furthest stage reached (recorded intents)")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.07), fontsize=7.5)
    ax.set_title("Where episodes fail (KITE's hands: fresh set s11000000; LEAP: s13000000; Shadow)", loc="left")
    save(fig, "cand_h_failure_stages")


# ---------------------------------------------------------------- I: offline on KITE's own hands
def fig_i_offline_kite_hands():
    md = (RD / "kite_hands_offline_readout.md").read_text()
    data = {}
    for part in md.split("## ")[1:]:
        h = part.split()[0].lower()
        for m in re.finditer(r"^\| (\w+) \| ([\d.]+) \[([\d.]+), ([\d.]+)\] \|", part, re.M):
            data.setdefault(h, {})[m.group(1)] = float(m.group(2))
    rows = [("kite_released", "kite"), ("cf3e_s0", "cf3e"), ("bnew_tail_s1", "bnew"), ("bw1_s2", "bw1"),
            ("rt1_s0", "rt1")]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(3)
    for i, (r, k) in enumerate(rows):
        vals = [data[h][r] for h in KITE_HANDS]
        b = ax.bar(x + (i - 2) * 0.16, vals, 0.14, color=DEC[k]["c"], label=DEC[k]["label"], lw=0)
        for xi, val in zip(x + (i - 2) * 0.16, vals):
            ax.text(xi, val + 0.2, f"{val:.1f}", ha="center", fontsize=6.2, color=INK2)
    for xi, h in zip(x, KITE_HANDS):
        ax.plot([xi - 0.42, xi + 0.42], [data[h]["no_movement"]] * 2, color=INK2, lw=1, ls=(0, (2, 2)))
    ax.text(2.42, data["allegro"]["no_movement"] + 0.3, "no movement", fontsize=7, color=INK2, ha="right")
    ax.set_xticks(x, ["Barrett (in GET training)", "Wuji (new to GET)", "Allegro (in GET training)"])
    ax.set_ylabel("Contact error (mm), lower is better")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.28), fontsize=7.5)
    ax.set_title("Offline on KITE's own hands (2,000 records each)", loc="left", pad=48)
    save(fig, "cand_i_offline_kite_hands")


if __name__ == "__main__":
    for f in [fig_a_offline_vs_live, fig_b_recorded_ladder, fig_c_task_policy_all, fig_d_calls3, fig_e_versions,
              fig_f_leap_forest, fig_g_component_swap, fig_h_failure_stages, fig_i_offline_kite_hands]:
        f()
