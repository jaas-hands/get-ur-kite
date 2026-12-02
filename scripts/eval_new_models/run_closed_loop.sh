#!/bin/bash
# Part B (docs/new_models_eval_plan.md): Barrett Objects Placing, shipped episodes 0-99, recorded oracle intents, 1 decoder call
# per step, mjlab on the laptop GPU: the same runner, settings and commands as CF-3e s0 in outputs/barrett_mjlab100.
# Needs a checkout of Janice's cf3e-evaluation at e1bb7a8 with patch_janice_runner.py applied (JANICE=<path>).
# One row at a time (15 GB RAM laptop); resumable. Usage: JANICE=... bash scripts/eval_new_models/run_closed_loop.sh [row ...]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
source scripts/eval_new_models/env.sh
: "${JANICE:?path to the patched cf3e-evaluation checkout}"
[ "$(git -C $JANICE rev-parse HEAD)" = e1bb7a88eb632c9c3c5d5131dacdadd25ddfd68c ] || { echo "JANICE not at e1bb7a8" >&2; exit 1; }
grep -q 'for decoder in DECODERS' $JANICE/scripts/run_barrett_comparison.py || { echo "runner not patched" >&2; exit 1; }
KITE_RUNS=$MAIN/outputs/barrett_mjlab100/kite   # KITE 73/100, same settings
export BARRETT_EPISODES=all BARRETT_BACKEND=mjlab BARRETT_DEVICE=cuda BARRETT_DECODERS=cf3e
rows=("$@"); [ $# -eq 0 ] && rows=("${ROWS[@]}")
for r in "${rows[@]}"; do
  o=$OUT/barrett_mjlab100/$r; mkdir -p $o; [ -e $o/kite ] || ln -s $KITE_RUNS $o/kite
  echo "$r: $(date -Is) branch commit $(git rev-parse --short HEAD)"
  (cd $JANICE && python scripts/run_barrett_comparison.py --checkpoint $GETKITE_RUNS/${RUN[$r]}/best.pt --out $o --resume)
  (cd $JANICE/scripts && PYTHONPATH=../src python analyze_barrett_comparison.py --run $o) > $o/analyze.log 2>&1 \
    || echo "$r: analysis failed, see $o/analyze.log"
done
