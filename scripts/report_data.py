"""Data loaders and shared style for the report figures (scripts/plot_report.py). Nothing is recomputed: every number
comes from a saved result or a committed readout.

Inputs (outputs/ is git-ignored; copy or extract them first)
  outputs/leap_head/cluster_kite_code/   b0-ds.baselines.json, b0-ds.baselines.hands.jsonl, b3/*.json, b4/*/test.json
                                         KITE baselines B1-B4 (cluster, kite_code)
  outputs/new_models/offline/bnew_tail_s{0,1,2}/ours_<split>.json
                                         GETyourKITE offline (B-new + tail, 3 seeds), scored with our contact metric
  outputs/new_models/shadow/stage2/      get_rows.json, kite_*.json (Shadow offline)
  outputs/report_data/*.json, *.md       readouts from branch eval/new-models (docs/<name>), extracted with
                                         git show origin/eval/new-models:docs/<name>
  outputs/task_policy_cluster/           {barrett,wuji,allegro}_readout.json, grasp_tests/rt1_readout.json,
                                         nh_readout_final.json, leap/leap_readout.json (task-policy readouts)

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

ROOT = Path(__file__).resolve().parents[1]
CLUSTER = ROOT / "outputs" / "leap_head" / "cluster_kite_code"
NEW = ROOT / "outputs" / "new_models"
# GETyourKITE as shown in the offline figures: B-new + tail (lowest validation error), 3 training seeds.
GET = [NEW / "offline" / f"bnew_tail_s{s}" for s in range(3)]
RD = ROOT / "outputs" / "report_data"
TP = ROOT / "outputs" / "task_policy_cluster"

SPLITS = ["test_finger_subset", "test_joint_count", "test_geometry", "test_combined"]
SPLIT_LABEL = {"test_finger_subset": "Finger subset", "test_joint_count": "Joint count",
               "test_geometry": "Geometry", "test_combined": "Combined"}
LEAP = ["leapnom", "leapfs", "leapjc", "leapgeo", "leapcomb"]
LEAP_LABEL = {"leapnom": "LEAP", "leapfs": "LEAP: finger subset", "leapjc": "LEAP: joint count",
              "leapgeo": "LEAP: geometry", "leapcomb": "LEAP: combined"}
KITE_HANDS = ["barrett", "wuji", "allegro"]
NH7 = ["inspire", "aero", "ability", "xhand", "schunk", "metahand", "sharpa"]
NH5 = ["inspire", "aero", "sharpa", "metahand", "schunk"]

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.8, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 100, "savefig.dpi": 220,
    "savefig.bbox": "tight", "savefig.facecolor": "white", "pdf.fonttype": 42,
}
plt.rcParams.update(STYLE)


def nice(h):
    return LEAP_LABEL.get(h, {"xhand": "XHand", "metahand": "MetaHand"}.get(h, h.capitalize()))


def jl(p):
    return json.loads(Path(p).read_text())


# ---------------------------------------------------------------- offline (contact error, mm)
def get_split(split):
    """GETyourKITE offline error on a test split, example-weighted mean over its hands; one value per seed."""
    return [jl(d / f"ours_{split}.json")["mean"]["ours_mm"] for d in GET]


def get_hand(hand, split):
    """GETyourKITE offline error on one hand; one value per seed."""
    return [next(r["ours_mm"] for r in jl(d / f"ours_{split}.json")["per_hand"] if r["hand"] == hand) for d in GET]


# ---------------------------------------------------------------- task policy (successes / 100, per seed)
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


# ---------------------------------------------------------------- recorded intents: furthest stage per episode
STAGES = ["contact", "grasp", "lift", "carry", "late"]  # "late": reached carry but failed KITE's success rule


def parse_stages(md):
    """Stage table of docs/nh2_readout.md -> {hand: {row: [counts per stage..., successes]}}."""
    out, hand = {}, None
    for line in md.splitlines():
        m = re.match(r"^###? (\w+)\s*$", line)
        if m:
            hand = m.group(1)
        m = re.match(r"^\| (\w+) \| \d+ \| \d+/\d+ \([\d.]+%\) \| \[[\d., ]+\] \| ([\d/]+); (\d+) \|", line)
        if m and hand:
            out.setdefault(hand, {})[m.group(1)] = [int(x) for x in m.group(2).split("/")] + [int(m.group(3))]
    return out
