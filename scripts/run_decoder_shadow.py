"""Shadow decoding (diagnostic D1, docs/task_policy_diagnostics_plan.md): KITE's decoder drives, ours are logged.

    python scripts/run_decoder_shadow.py --source policy --hand barrett --seed 2 --start-index 0 --count 10 \\
        --rows bnew_tail_s1=outputs/runs/eval/bnew_tail_s1/best.pt,bw1_s3=... --out OUT
    python scripts/run_decoder_shadow.py --source recorded --hand wuji --start-index 0 --count 10 --rows ... --out OUT

Writes OUT/shadow.npz (see getkite.decoder_shadow), OUT/results.npz (KITE's evaluator) and OUT/run_manifest.json.
Extra Hydra overrides go after `--`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from getkite.decoder_shadow import REPLAY_CONFIG, run_policy_shadow, run_recorded_shadow  # noqa: E402


def parse_rows(s):
    rows = dict(x.split("=", 1) for x in s.split(",") if x)
    for name, p in rows.items():
        if not Path(p).is_file():
            raise SystemExit(f"checkpoint for {name} not found: {p}")
    return rows


def main() -> int:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("policy", "recorded"), required=True)
    ap.add_argument("--hand", choices=sorted(REPLAY_CONFIG), required=True)
    ap.add_argument("--seed", type=int, choices=(1, 2, 3), default=2, help="policy seed (source=policy)")
    ap.add_argument("--rows", type=parse_rows, required=True, help="name=checkpoint,...")
    ap.add_argument("--count", type=int)
    ap.add_argument("--start-index", type=int)
    ap.add_argument("--device")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.source == "policy":
        m = run_policy_shadow(hand=a.hand, seed=a.seed, rows=a.rows, out=a.out, count=a.count,
                              start_index=a.start_index, device=a.device, extra=extra)
    else:
        m = run_recorded_shadow(hand=a.hand, rows=a.rows, out=a.out, count=a.count, start_index=a.start_index,
                                device=a.device, extra=extra)
    print(json.dumps({k: m.get(k) for k in ("status", "seconds", "summary")}, indent=2, default=str))
    return 0 if m["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
