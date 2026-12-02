"""Link the KITE authors' task (interaction) policy bundle into the KITE checkout.

The bundle (KITE_task_policies_1361595: six iDP3 policies, their evaluators, configs and test
episodes) was shared with us privately and must NOT be committed or published. This script
only writes inside third_party/KITE (symlinks for the large .pt files, copies for the small
scripts and configs, since the evaluators find KITE's root from their own resolved path), which is a submodule our repo never tracks the
contents of (and `.gitmodules` sets `ignore = untracked`). Nothing from the bundle enters git.

    python scripts/install_kite_task_policies.py --bundle /path/to/KITE_task_policies_1361595
    python scripts/install_kite_task_policies.py --check     # verify links + SHA256, change nothing
    python scripts/install_kite_task_policies.py --uninstall

The bundle path defaults to $GETKITE_TASK_POLICY_BUNDLE. The KITE checkout defaults to
$GETKITE_KITE_ROOT, else third_party/KITE. The bundle is pinned to KITE commit 1361595.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PINNED_COMMIT = "136159544aea68f5e8b6cc64f17d221e825e3eee"
SUMS = "TASK_POLICY_SHA256SUMS"


def kite_root() -> Path:
    return Path(os.environ.get("GETKITE_KITE_ROOT", REPO / "third_party" / "KITE")).expanduser().resolve()


def bundle_files(bundle: Path) -> list[tuple[str, str]]:
    """(sha256, relative path) for every file listed in the bundle's checksum file."""
    rows = []
    for line in (bundle / SUMS).read_text().splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            rows.append((digest, rel.strip()))
    return rows


def linked(rel: str) -> bool:
    """Only the policy weights are symlinked. Everything else is copied: the evaluators find KITE's root
    from their own resolved path, and the placing test episodes name their source episodes by a path
    relative to their own resolved location (experiment/data/high_level_policy/, which only KITE has)."""
    return rel.startswith("experiment/checkpoints/")


def is_ours(src: Path, dst: Path, digest: str) -> bool:
    """dst is what this script installs for src (any form: used for uninstall)."""
    if dst.is_symlink():
        return dst.resolve() == src.resolve()
    return dst.is_file() and sha256(dst) == digest


def installed_right(src: Path, dst: Path, rel: str, digest: str) -> bool:
    if linked(rel):
        return dst.is_symlink() and dst.resolve() == src.resolve()
    return not dst.is_symlink() and dst.is_file() and sha256(dst) == digest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=os.environ.get("GETKITE_TASK_POLICY_BUNDLE"))
    ap.add_argument("--check", action="store_true", help="verify only")
    ap.add_argument("--uninstall", action="store_true", help="remove the links this script made")
    ap.add_argument("--skip-hash", action="store_true", help="skip SHA256 of the bundle (1.9 GB read)")
    args = ap.parse_args()
    if not args.bundle:
        ap.error("pass --bundle or set GETKITE_TASK_POLICY_BUNDLE")
    bundle = Path(args.bundle).expanduser().resolve()
    kite = kite_root()
    if not (bundle / SUMS).is_file():
        sys.exit(f"{bundle} has no {SUMS}; is this the unpacked KITE_task_policies_1361595 folder?")
    if not (kite / "experiment" / "pipeline_high_low_policy.py").is_file():
        sys.exit(f"No KITE checkout at {kite} (set GETKITE_KITE_ROOT or init the submodule)")

    head = subprocess.run(["git", "-C", str(kite), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != PINNED_COMMIT:
        print(f"WARNING: KITE is at {head or '?'}, the bundle was built for {PINNED_COMMIT}", file=sys.stderr)

    rows = bundle_files(bundle)
    bad = 0
    for digest, rel in rows:
        src, dst = bundle / rel, kite / rel
        if args.uninstall:
            if is_ours(src, dst, digest):
                dst.unlink()
            continue
        if not args.skip_hash and sha256(src) != digest:
            print(f"HASH MISMATCH {rel}", file=sys.stderr)
            bad += 1
            continue
        if installed_right(src, dst, rel, digest):
            continue
        if not args.check and is_ours(src, dst, digest):
            dst.unlink()  # installed by an older version of this script in the other form (link vs copy)
        if dst.exists() or dst.is_symlink():
            print(f"CONFLICT {dst} exists and is not our link; leaving it", file=sys.stderr)
            bad += 1
            continue
        if args.check:
            print(f"MISSING {rel}", file=sys.stderr)
            bad += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if linked(rel):
            dst.symlink_to(src)
        else:
            shutil.copyfile(src, dst)

    verb = "removed" if args.uninstall else ("checked" if args.check else "installed")
    print(f"{verb} {len(rows)} bundle files into {kite} ({bad} problems)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
