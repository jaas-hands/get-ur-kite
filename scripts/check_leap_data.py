"""Checks that the LEAP data the baselines read is the team's current data, before anything is trained or scored.

1. splits.json equals what the dataset code (kite_data.splits.make_splits) gives now. An old file (e.g. before the switch to
   15 validation topologies, Nov 18) has a different test_geometry split.
2. Every hand of the checked splits has its hand folder and exactly one examples file in examples/<regime>/<split>/, with the
   expected number of records (test 2,000, val 1,000), and no extra files.
3. Writes a manifest (split, hand, records, SHA256) so the files can be compared with the copy the decoder was scored on.

    python scripts/check_leap_data.py                          # GETKITE_LEAP_DATA / the submodule, default regime
    python scripts/check_leap_data.py --splits val test_geometry --manifest outputs/leap_data_manifest.json
Exit code 1 if any check fails (the reasons are printed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from getkite.leap.paths import data_dir, default_regime, examples_dir, hands_dir, splits_file

TESTS = ("test_finger_subset", "test_joint_count", "test_geometry", "test_combined")
EXPECTED = {"test_finger_subset": 36, "test_joint_count": 378, "test_geometry": 40, "test_combined": 216, "val": 105}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--regime", default=default_regime())
    ap.add_argument("--splits", nargs="+", default=list(TESTS))
    ap.add_argument("--records", nargs="*", metavar="KIND=N", default=["test=2000", "val=1000"],
                    help="expected records per hand by split kind")
    ap.add_argument("--manifest", type=Path, default=None, help="write split / hand / records / sha256 here (json)")
    args = ap.parse_args()
    want_n = {k: int(v) for k, v in (x.split("=") for x in args.records)}
    errors: list[str] = []
    print(f"data {data_dir()}  regime {args.regime}")

    from kite_data.splits import make_splits

    current = make_splits()["hands"]
    on_disk = json.loads(splits_file().read_text())["hands"]
    for s in sorted(set(current) | set(on_disk)):
        a, b = set(on_disk.get(s, [])), set(current.get(s, []))
        if a != b:
            errors.append(f"splits.json is stale: {s} has {len(a)} hands, the dataset code gives {len(b)} "
                          f"({len(a & b)} shared). Fix: python -m kite_data.splits --out {splits_file()}")

    rows = []
    for split in args.splits:
        hands = current[split]
        if split in EXPECTED and len(hands) != EXPECTED[split]:
            errors.append(f"{split}: {len(hands)} hands, expected {EXPECTED[split]}")
        folder = examples_dir(args.regime) / split
        files = {p.stem: p for p in folder.glob("*.npz")} if folder.is_dir() else {}
        missing = [h for h in hands if h not in files]
        extra = sorted(set(files) - set(hands))
        no_hand = [h for h in hands if not (hands_dir() / h / "hand.json").is_file()]
        if missing:
            errors.append(f"{split}: {len(missing)} of {len(hands)} hands have no examples in {folder} (e.g. {missing[0]})")
        if extra:
            errors.append(f"{split}: {len(extra)} files in {folder} for hands not in the split (e.g. {extra[0]})")
        if no_hand:
            errors.append(f"{split}: {len(no_hand)} hands have no folder in {hands_dir()} (e.g. {no_hand[0]})")
        n_exp = want_n.get("test" if split.startswith("test") else split)
        bad_n = 0
        for h in hands:
            if h not in files:
                continue
            with np.load(files[h]) as z:
                n = int(z["k"].shape[0])
                hid = str(z["hand_id"])
            if hid != h:
                errors.append(f"{files[h]}: hand_id {hid}")
            if n_exp is not None and n != n_exp:
                bad_n += 1
            rows.append({"split": split, "hand": h, "records": n, "sha256": sha256(files[h])})
        if bad_n:
            errors.append(f"{split}: {bad_n} files without {n_exp} records")
        print(f"  {split:20s} {len(hands):4d} hands  {len(hands) - len(missing):4d} files", flush=True)

    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps({"data": str(data_dir()), "regime": args.regime, "files": rows}, indent=1) + "\n")
        print(f"manifest -> {args.manifest}")
    for e in errors:
        print("FAIL", e)
    print("OK" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
