"""Merge chunked task-policy runs into success rates, and pair decoders episode by episode.

    python scripts/summarize_task_policy.py <runs>/task_policy [--out summary.json]

Reads <task>/<hand>/<decoder>/seed_<n>/[chunk_*/]results.npz (KITE's evaluator output). Prints one
line per (task, hand, decoder, seed) and, where two decoders ran on the same episodes, the paired
counts (both succeed / only one / neither).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path: Path) -> dict[int, bool]:
    with np.load(path, allow_pickle=True) as z:
        ids = np.asarray(z["source_indices"]).reshape(-1).tolist()
        succ = np.asarray(z["success"]).astype(bool).reshape(-1).tolist()
    if len(ids) != len(succ):
        raise ValueError(f"{path}: {len(ids)} indices vs {len(succ)} results")
    return dict(zip(map(int, ids), succ))


def collect(root: Path) -> dict[tuple, dict[int, bool]]:
    runs: dict[tuple, dict[int, bool]] = defaultdict(dict)
    for f in sorted(root.glob("*/*/*/seed_*/**/results.npz")):
        rel = f.relative_to(root).parts
        key = (rel[0], rel[1], rel[2], int(rel[3].split("_")[1]))
        for ep, ok in load(f).items():
            if ep in runs[key] and runs[key][ep] != ok:
                raise ValueError(f"episode {ep} of {key} appears twice with different results")
            runs[key][ep] = ok
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    runs = collect(a.root)
    rows, pairs = [], []
    for (task, hand, dec, seed), eps in sorted(runs.items()):
        n, k = len(eps), sum(eps.values())
        rows.append(dict(task=task, hand=hand, decoder=dec, seed=seed, episodes=n, successes=k))
        print(f"{task:9s} {hand:14s} {dec:6s} seed {seed}: {k:3d}/{n:<3d} ({100 * k / max(n, 1):.0f} %)")
    groups = defaultdict(dict)
    for (task, hand, dec, seed), eps in runs.items():
        groups[(task, hand, seed)][dec] = eps
    for (task, hand, seed), decs in sorted(groups.items()):
        names = sorted(decs)
        for i, d1 in enumerate(names):
            for d2 in names[i + 1:]:
                common = sorted(set(decs[d1]) & set(decs[d2]))
                a1 = np.array([decs[d1][e] for e in common]); a2 = np.array([decs[d2][e] for e in common])
                p = dict(task=task, hand=hand, seed=seed, a=d1, b=d2, episodes=len(common),
                         both=int((a1 & a2).sum()), only_a=int((a1 & ~a2).sum()),
                         only_b=int((~a1 & a2).sum()), neither=int((~a1 & ~a2).sum()))
                pairs.append(p)
                print(f"paired {task} {hand} seed {seed} ({len(common)} eps): both {p['both']}, "
                      f"only {d1} {p['only_a']}, only {d2} {p['only_b']}, neither {p['neither']}")
    if a.out:
        a.out.write_text(json.dumps({"runs": rows, "paired": pairs}, indent=2) + "\n")


if __name__ == "__main__":
    main()
