"""Readout of docs/task_policy_grasp_tests_plan.md (T1 gain probe, T2 swap, T3 step size), as declared there.

    python scripts/readout_grasp_tests.py variants --runs RUNS --out OUT.json     # T2/T3
    python scripts/readout_grasp_tests.py probe --probe-root DIR --out OUT.json   # T1

RUNS: the cluster run root with task_policy/placing/<hand>/<row>/seed_2 (unmodified rows and KITE) and
task_policy_variants/<hand>/<variant>_<row>/seed_2. Prints tables; writes all numbers to OUT.json (not into the repo).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

HANDS = ("barrett", "wuji", "allegro")
ROWS = ("bnew_tail_s1", "bw1_s3")
VARIANTS = ("kfingers", "kwrist", "af2", "af3", "aw15_af2", "calls3")
KITE_DIR = {"barrett": "kite", "wuji": "kite", "allegro": "kite_rerun"}


def load(folder: Path):
    """episode -> (success, max_object_z) over chunk_*_n10 (smoke chunks excluded)."""
    out = {}
    for f in sorted(glob.glob(str(folder / "chunk_*_n10" / "results.npz"))):
        with np.load(f, allow_pickle=True) as z:
            for e, s, m in zip(z["source_indices"], z["success"], z["max_object_z"]):
                out[int(e)] = (bool(s), float(m))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def mcnemar(a: dict, b: dict):
    from scipy.stats import binomtest

    common = sorted(set(a) & set(b))
    x = sum(a[e][0] and not b[e][0] for e in common)
    y = sum(b[e][0] and not a[e][0] for e in common)
    return x, y, (binomtest(x, x + y, 0.5).pvalue if x + y else 1.0)


def stages(runs: dict, rest: dict):
    c = {"success": 0, "never_lifted": 0, "lifted_failed": 0}
    for e, (s, m) in runs.items():
        if s:
            c["success"] += 1
        elif m - rest[e] < 0.02:
            c["never_lifted"] += 1
        else:
            c["lifted_failed"] += 1
    return c


def variants(a):
    rep = {}
    for h in HANDS:
        base = a.runs / "task_policy" / "placing" / h
        kite = load(base / KITE_DIR[h] / f"seed_{a.seed}")
        table = {"kite": kite}
        for r in ROWS:
            table[r] = load(base / r / f"seed_{a.seed}")
            for v in VARIANTS:
                if not (a.runs / "task_policy_variants" / h / f"{v}_{r}" / f"seed_{a.seed}").is_dir():
                    continue
                table[f"{v}_{r}"] = load(a.runs / "task_policy_variants" / h / f"{v}_{r}" / f"seed_{a.seed}")
        everything = [t for t in table.values() if t]
        rest = {e: min(t[e][1] for t in everything if e in t) for e in kite}
        H = rep[h] = {}
        print(f"\n== {h} (policy seed {a.seed})   KITE {sum(s for s, _ in kite.values())}/{len(kite)}")
        print(f"  {'row':24} {'succ/n':>8} {'wilson95':>11} | {'vs same row unmodified':>26} | {'vs KITE':>20} | stages: never lifted / lifted, failed")
        for name, t in table.items():
            if name == "kite" or not t:
                if name != "kite":
                    print(f"  {name:24} (no runs)")
                continue
            k, n = sum(s for s, _ in t.values()), len(t)
            lo, hi = wilson(k, n)
            st = stages(t, rest)
            row = {"successes": k, "episodes": n, "wilson95": [lo, hi], "stages": st}
            base_row = next((r for r in ROWS if name.endswith(r)), None)
            line = f"  {name:24} {k:4d}/{n:<3d} {lo:4.0f}-{hi:3.0f} % |"
            if name not in ROWS and base_row and table[base_row]:
                x, y, p = mcnemar(t, table[base_row])
                row["vs_row"] = {"only_variant": x, "only_row": y, "p": p}
                line += f" +{x:3d} / -{y:3d}  p={p:<8.2g}   |"
            else:
                line += f" {'':26}|"
            x, y, p = mcnemar(t, kite)
            row["vs_kite"] = {"only_row": x, "only_kite": y, "p": p}
            line += f" {x:3d} / {y:3d} p={p:<8.2g}| {st['never_lifted']:3d} / {st['lifted_failed']:3d}"
            print(line)
            H[name] = row
        H["kite"] = {"successes": sum(s for s, _ in kite.values()), "episodes": len(kite), "stages": stages(kite, rest)}
    return rep


def probe(a):
    rep = {}
    for h in HANDS:
        files = sorted(glob.glob(str(a.probe_root / h / "chunk_*" / "gain_probe.npz")))
        if not files:
            continue
        zs = [np.load(f, allow_pickle=True) for f in files]
        decs = [str(d) for d in zs[0]["decoders"]]
        perts = [str(p) for p in zs[0]["perturbations"]]
        lo, hi = zs[0]["joint_lower"], zs[0]["joint_upper"]
        rng = np.maximum((hi - lo)[6:], 1e-6)
        start = np.concatenate([z["start"] for z in zs])
        ref = np.concatenate([z["ref"] for z in zs])
        its = np.concatenate([z["iterates"] for z in zs])  # (S, Dec, K, D)
        pert = np.concatenate([z["pert"] for z in zs])
        H = rep[h] = {"samples": int(len(start)), "decoders": decs, "perturbations": {}}
        print(f"\n== {h}: {len(start) // len(perts)} probed states; fraction of the way to KITE's target covered after 1 / 5 calls (median [IQR])")
        print("  " + f"{'perturbation':16}" + "".join(f"{d:>26}" for d in decs))
        for p, pname in enumerate(perts):
            m = pert == p
            if pname.startswith("fingers"):
                e0 = (np.abs(start[m, 6:] - ref[m, 6:]) / rng).mean(-1)
                ek = (np.abs(its[m][:, :, :, 6:] - ref[m][:, None, None, 6:]) / rng).mean(-1)
            else:
                e0 = np.linalg.norm(start[m, :3] - ref[m, :3], axis=-1)
                ek = np.linalg.norm(its[m][:, :, :, :3] - ref[m][:, None, None, :3], axis=-1)
            frac = 1 - ek / np.maximum(e0, 1e-9)[:, None, None]  # (S, Dec, K)
            P = H["perturbations"][pname] = {}
            cells = []
            for d, dn in enumerate(decs):
                q1, q5 = frac[:, d, 0], frac[:, d, -1]
                P[dn] = {"after1": [float(x) for x in np.percentile(q1, (25, 50, 75))],
                         "after5": [float(x) for x in np.percentile(q5, (25, 50, 75))]}
                cells.append(f"{np.median(q1):+.2f} / {np.median(q5):+.2f} [{np.percentile(q5, 25):+.2f},{np.percentile(q5, 75):+.2f}]")
            print("  " + f"{pname:16}" + "".join(f"{c:>26}" for c in cells))
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("variants", "probe"))
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--seed", type=int, default=2, help="policy seed (variants mode)")
    ap.add_argument("--probe-root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rep = variants(a) if a.mode == "variants" else probe(a)
    a.out.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"\nwritten {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
