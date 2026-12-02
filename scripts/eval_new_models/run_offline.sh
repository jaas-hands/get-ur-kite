#!/bin/bash
# Part A (docs/new_models_eval_plan.md): predict_j1 + our contact metric on kite_code val and the 4 test splits, one row at a
# time. Resumable (a row with summary.json and all ours_*.json is skipped). Usage: bash scripts/eval_new_models/run_offline.sh [row ...]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
source scripts/eval_new_models/env.sh
SPLITS=(val test_finger_subset test_joint_count test_geometry test_combined)
rows=("$@"); [ $# -eq 0 ] && rows=(cf3e_s0_check "${ROWS[@]}")
for r in "${rows[@]}"; do
  ck=$GETKITE_RUNS/${RUN[$r]}/best.pt; o=$OUT/offline/$r; s=("${SPLITS[@]}")
  [ "$r" = cf3e_s0_check ] && s=(val)   # identity check against outputs/cf3e_s0_kite_code/summary.json
  if [ -f $o/summary.json ]; then echo "$r: predictions present"; else
    echo "$r: predicting ($(sha256sum $ck | cut -c1-16)) at $(git rev-parse --short HEAD)"
    python scripts/eval_new_models/run_predict_j1.py "$PWD" --ckpt $ck --data $GETKITE_LEAP_DATA --regime kite_code \
      --splits "${s[@]}" --out $o
  fi
  t=(); for x in "${s[@]}"; do [ $x = val ] || [ -f $o/ours_$x.json ] || t+=($x); done
  [ ${#t[@]} -eq 0 ] || python scripts/eval_new_models/score_ours.py $o "${t[@]}"
done
