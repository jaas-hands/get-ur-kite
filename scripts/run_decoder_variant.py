"""T1-T3 of docs/task_policy_grasp_tests_plan.md: the task policy with a decoder variant, or the gain probe.

    # T2/T3: our decoder in control, modified (fingers/wrist from KITE, step gains, calls per step)
    python scripts/run_decoder_variant.py variant --hand wuji --seed 2 --checkpoint .../bw1_s3/best.pt \\
        --fingers-from kite --start-index 0 --count 10 --out OUT
    python scripts/run_decoder_variant.py variant ... --alpha-fingers 2 --alpha-wrist 1.5 --calls 1 --out OUT
    # T1: KITE in control; perturbed-start gains of KITE's decoder and ours (closing sign from the D1 readout)
    python scripts/run_decoder_variant.py probe --hand wuji --seed 2 --rows name=ckpt,... \\
        --closing-json diagnostics_readout.json --start-index 0 --count 10 --out OUT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from getkite.decoder_variants import run_gain_probe, run_variant  # noqa: E402


def main() -> int:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("variant", "probe"))
    ap.add_argument("--hand", required=True, help="barrett, wuji, allegro, or an NH hand nh_<name> (task-policy NH root)")
    ap.add_argument("--seed", type=int, choices=(1, 2, 3), default=2)
    ap.add_argument("--checkpoint")
    ap.add_argument("--fingers-from", choices=("ours", "kite"), default="ours")
    ap.add_argument("--wrist-from", choices=("ours", "kite"), default="ours")
    ap.add_argument("--alpha-fingers", type=float, default=1.0)
    ap.add_argument("--alpha-wrist", type=float, default=1.0)
    ap.add_argument("--calls", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--rows", help="probe: name=ckpt,...")
    ap.add_argument("--closing-json", type=Path, help="probe: D1 readout json with closing_sign per hand")
    ap.add_argument("--count", type=int)
    ap.add_argument("--start-index", type=int)
    ap.add_argument("--device")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.hand.startswith("nh_") and "kite" in (getattr(a, "fingers_from", "ours"), getattr(a, "wrist_from", "ours")):
        ap.error("NH hands have no KITE decoder: --fingers-from/--wrist-from kite are not available")
    if a.mode == "variant":
        if not a.checkpoint or not Path(a.checkpoint).is_file():
            ap.error("variant needs an existing --checkpoint")
        m = run_variant(hand=a.hand, seed=a.seed, checkpoint=a.checkpoint, out=a.out, count=a.count,
                        start_index=a.start_index, device=a.device, extra=extra,
                        variant=dict(fingers_from=a.fingers_from, wrist_from=a.wrist_from,
                                     alpha_fingers=a.alpha_fingers, alpha_wrist=a.alpha_wrist, calls=a.calls))
    else:
        rows = dict(x.split("=", 1) for x in (a.rows or "").split(",") if x)
        if not rows or not a.closing_json:
            ap.error("probe needs --rows and --closing-json")
        sign = json.loads(a.closing_json.read_text())[a.hand]["closing_sign"]
        m = run_gain_probe(hand=a.hand, seed=a.seed, rows=rows, out=a.out, closing_sign=sign, count=a.count,
                           start_index=a.start_index, device=a.device, extra=extra)
    print(json.dumps({k: m.get(k) for k in ("status", "seconds", "summary", "variant")}, indent=2, default=str))
    return 0 if m["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
