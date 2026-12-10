"""Readout of docs/task_policy_leap_plan.md, as declared there.

    python scripts/readout_leap.py --placing RUNS/task_policy/placing --variants RUNS/task_policy_variants --out OUT.json

Per LEAP hand and policy seed (seeds separately): success / episodes with Wilson 95 % intervals and error counts for
cf3e_s0, bnew_tail_s1, bw1_s2, rt1_s0 and rt1_s0_calls3; paired exact McNemar of rt1_s0 against cf3e_s0 and bw1_s2,
and of rt1_s0_calls3 against rt1_s0. Per variant, row and seed: the paired difference to the nominal hand (variant
minus nominal, same row, seed and episodes) in percentage points with a 95 % interval (normal approximation for a
paired difference of proportions). Errored episodes count as failures. Writes all numbers to OUT.json (not into the
repo).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from readout_grasp_tests import load, mcnemar, wilson
from readout_nh import errors

HANDS = ("leapnom", "leapfs", "leapjc", "leapgeo", "leapcomb")
ROWS = ("cf3e_s0", "bnew_tail_s1", "bw1_s2", "rt1_s0", "rt1_s0_calls3")
COMPS = {"rt1_s0": (("cf3e_s0", "cf3e"), ("bw1_s2", "bw1")), "rt1_s0_calls3": (("rt1_s0", "plain"),)}


def paired_diff(var: dict, nom: dict):
    """Variant minus nominal success rate on common episodes, percentage points, with a 95 % interval."""
    common = sorted(set(var) & set(nom))
    n = len(common)
    if not n:
        return None
    b = sum(var[e][0] and not nom[e][0] for e in common)
    c = sum(nom[e][0] and not var[e][0] for e in common)
    d = (b - c) / n
    se = math.sqrt(max((b + c) / n - d * d, 0.0) / n)
    return {"diff_pp": 100 * d, "ci95_pp": [100 * (d - 1.96 * se), 100 * (d + 1.96 * se)], "episodes": n,
            "only_variant": b, "only_nominal": c}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--placing", type=Path, required=True)
    ap.add_argument("--variants", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    def folder(h, r, s):
        base = a.variants if r == "rt1_s0_calls3" else a.placing
        return base / f"nh_{h}" / r / f"seed_{s}"

    runs = {(h, r, s): load(folder(h, r, s)) for h in HANDS for r in ROWS for s in (1, 2, 3)}
    rep = {}
    for h in HANDS:
        for s in (1, 2, 3):
            R = rep.setdefault(h, {})[f"seed_{s}"] = {}
            print(f"\n== nh_{h}, policy seed {s}")
            for r in ROWS:
                d = runs[(h, r, s)]
                if not d:
                    print(f"  {r:15} (no runs)")
                    continue
                k, n, e = sum(v for v, _ in d.values()), len(d), errors(folder(h, r, s))
                lo, hi = wilson(k, n)
                row = {"successes": k, "episodes": n, "errors": e, "wilson95": [lo, hi]}
                line = f"  {r:15} {k:3d}/{n:<3d} {lo:3.0f}-{hi:3.0f} %  err {e:3d}"
                for other, label in COMPS.get(r, ()):
                    if runs[(h, other, s)]:
                        x, y, p = mcnemar(d, runs[(h, other, s)])
                        row[f"vs_{label}"] = {"only_this": x, "only_other": y, "p": p}
                        line += f" | vs {label}: +{x}/-{y} p={p:.2g}"
                if h != "leapnom" and runs[("leapnom", r, s)]:
                    pdiff = paired_diff(d, runs[("leapnom", r, s)])
                    if pdiff:
                        row["vs_nominal"] = pdiff
                        line += f" | vs nom: {pdiff['diff_pp']:+.0f} pp [{pdiff['ci95_pp'][0]:+.0f}, {pdiff['ci95_pp'][1]:+.0f}]"
                print(line)
                R[r] = row
    a.out.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"\nwritten {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
