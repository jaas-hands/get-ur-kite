"""Readout of docs/task_policy_rt1_plan.md (R1 plain, R2 calls3), as declared there.

    python scripts/readout_rt1.py --runs RUNS --out OUT.json

Per hand and policy seed (seeds separately): success / 100 with Wilson 95 % intervals for KITE's decoder, B-new + tail
s1, BW-1 s3, rt1_s0, rt1_s2 and calls3 for each rt1 row; paired exact McNemar of each rt1 row against KITE and against
B-new + tail s1, and of calls3 against the same rt1 row plain. Writes all numbers to OUT.json (not into the repo).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from readout_grasp_tests import KITE_DIR, load, mcnemar, wilson

HANDS = ("barrett", "wuji", "allegro")
NEW = ("rt1_s0", "rt1_s2")
REFS = ("bnew_tail_s1", "bw1_s3")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rep = {}
    for h in HANDS:
        for s in (1, 2, 3):
            base = a.runs / "task_policy" / "placing" / h
            t = {"kite": load(base / KITE_DIR[h] / f"seed_{s}")}
            for r in REFS + NEW:
                t[r] = load(base / r / f"seed_{s}")
            for r in NEW:
                t[f"calls3_{r}"] = load(a.runs / "task_policy_variants" / h / f"calls3_{r}" / f"seed_{s}")
            R = rep.setdefault(h, {})[f"seed_{s}"] = {}
            print(f"\n== {h}, policy seed {s}")
            for name, d in t.items():
                if not d:
                    print(f"  {name:22} (no runs)")
                    continue
                k, n = sum(v for v, _ in d.values()), len(d)
                lo, hi = wilson(k, n)
                row = {"successes": k, "episodes": n, "wilson95": [lo, hi]}
                line = f"  {name:22} {k:3d}/{n:<3d} {lo:3.0f}-{hi:3.0f} %"
                comps = []
                if name in NEW:
                    comps = [("kite", "kite"), ("bnew_tail_s1", "bnew")]
                elif name.startswith("calls3_"):
                    comps = [(name[len("calls3_"):], "plain")]
                for other, label in comps:
                    if t.get(other):
                        x, y, p = mcnemar(d, t[other])
                        row[f"vs_{label}"] = {"only_this": x, "only_other": y, "p": p}
                        line += f" | vs {label}: +{x}/-{y} p={p:.2g}"
                print(line)
                R[name] = row
    a.out.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"\nwritten {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
