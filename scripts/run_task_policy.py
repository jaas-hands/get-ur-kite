"""Run a KITE task (interaction) policy with KITE's decoder or ours, on KITE's test episodes.

    export GETKITE_KITE_ROOT=/path/to/KITE MUJOCO_GL=egl   # bundle installed there first
    python scripts/run_task_policy.py --task placing --hand barrett --seed 1 --decoder kite --count 1
    python scripts/run_task_policy.py --task placing --hand barrett --seed 1 --decoder cf3e \\
        --checkpoint outputs/runs/cf3e_long_hf/best.pt --count 1

Writes <out>/results.npz (KITE's evaluator output), <out>/run_manifest.json and, for our
decoders, the per-call action trace. Default out: outputs/task_policy/<task>/<hand>/<decoder>/seed_<n>.
Extra Hydra overrides go after `--`, e.g. `-- policy_eval.proprio_source=executed`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from getkite.policy_rollout import DECODERS, TASKS, run_task_policy  # noqa: E402


def main() -> int:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--hand", required=True)
    ap.add_argument("--seed", type=int, choices=(1, 2, 3), default=1, help="policy seed")
    ap.add_argument("--decoder", choices=sorted(DECODERS), default="kite")
    ap.add_argument("--checkpoint")
    ap.add_argument("--count", type=int, help="episodes (default: all 100)")
    ap.add_argument("--start-index", type=int)
    ap.add_argument("--indices", type=lambda s: [int(x) for x in s.split(",")], help="e.g. 0,5,86")
    ap.add_argument("--device", help="policy device, e.g. cuda or cpu")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = a.out or REPO / "outputs" / "task_policy" / a.task / a.hand / a.decoder / f"seed_{a.seed}"
    m = run_task_policy(task=a.task, hand=a.hand, seed=a.seed, decoder=a.decoder, checkpoint=a.checkpoint,
                        out=out, count=a.count, start_index=a.start_index, indices=a.indices,
                        device=a.device, extra=extra)
    print(json.dumps({k: m.get(k) for k in ("status", "seconds", "decoder_calls", "summary")}, indent=2))
    return 0 if m["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
