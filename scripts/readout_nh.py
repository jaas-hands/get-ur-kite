"""Readout of docs/task_policy_nh_plan.md, as declared there.

    python scripts/readout_nh.py --placing RUNS/task_policy/placing --variants RUNS/task_policy_variants --out OUT.json

Per NH hand and policy seed (seeds separately): success / episodes with Wilson 95 % intervals and error counts for
rt1_s0, rt1_s2, bnew_tail_s1, bw1_s3 and rt1_s0_calls3; paired exact McNemar of rt1_s0 against bnew_tail_s1 and
bw1_s3, and of rt1_s0_calls3 against rt1_s0. Errored episodes count as failures. Writes all numbers to OUT.json
(not into the repo).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from readout_grasp_tests import load, mcnemar, wilson

HANDS = ("inspire", "aero", "ability", "xhand", "schunk", "metahand", "sharpa")
ROWS = ("rt1_s0", "rt1_s2", "bnew_tail_s1", "bw1_s3", "rt1_s0_calls3")
COMPS = {"rt1_s0": (("bnew_tail_s1", "bnew"), ("bw1_s3", "bw1")), "rt1_s0_calls3": (("rt1_s0", "plain"),)}


def errors(folder: Path) -> int:
    n = 0
    for f in glob.glob(str(folder / "chunk_*_n10" / "results.npz")):
        with np.load(f, allow_pickle=True) as z:
            n += sum(bool(str(m)) for m in z["error_messages"])
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--placing", type=Path, required=True)
    ap.add_argument("--variants", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rep = {}
    for h in HANDS:
        for s in (1, 2, 3):
            dirs = {r: a.placing / f"nh_{h}" / r / f"seed_{s}" for r in ROWS[:-1]}
            dirs["rt1_s0_calls3"] = a.variants / f"nh_{h}" / "rt1_s0_calls3" / f"seed_{s}"
            t = {r: load(d) for r, d in dirs.items()}
            R = rep.setdefault(h, {})[f"seed_{s}"] = {}
            print(f"\n== nh_{h}, policy seed {s}")
            for r, d in t.items():
                if not d:
                    print(f"  {r:15} (no runs)")
                    continue
                k, n, e = sum(v for v, _ in d.values()), len(d), errors(dirs[r])
                lo, hi = wilson(k, n)
                row = {"successes": k, "episodes": n, "errors": e, "wilson95": [lo, hi]}
                line = f"  {r:15} {k:3d}/{n:<3d} {lo:3.0f}-{hi:3.0f} %  err {e:3d}"
                for other, label in COMPS.get(r, ()):
                    if t.get(other):
                        x, y, p = mcnemar(d, t[other])
                        row[f"vs_{label}"] = {"only_this": x, "only_other": y, "p": p}
                        line += f" | vs {label}: +{x}/-{y} p={p:.2g}"
                print(line)
                R[r] = row
    a.out.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"\nwritten {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
