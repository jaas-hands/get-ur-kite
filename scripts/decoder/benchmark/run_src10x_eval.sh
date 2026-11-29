#!/bin/bash
# Readout for arm (C) src10x (Anushka's predeclared design): numbers for her rule, with (C), CF-3e and the CF-3h ctrl (the matched
# control) scored in the same run. Primary: sz (hedging_gain) on Allegro / Barrett val >= 5 % lower than CF-3e in 3/3 seeds on both
# hands. Guards (reported): single-call near-goal corr_mm <= +0.20 mm; 3-call no more than 5 % worse; held-out bodies <= +0.10 mm
# (training log). Plus the live sim on the 34-episode Barrett list (run separately with scripts/closed_loop_sim/).
#   bash scripts/decoder/benchmark/run_src10x_eval.sh
set -euo pipefail
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
SYS=()
for s in 0 1 2; do
  sfx=""; [ "$s" = 0 ] || sfx="_s$s"
  SYS+=("cf3e_s$s=\${GETKITE_RUNS}/cf3e_long_hf$sfx/best.pt" "src10x_s$s=\${GETKITE_RUNS}/cf3i_src10x_hf$sfx/best.pt"
        "cf3hctrl_s$s=\${GETKITE_RUNS}/cf3h_ctrl_hf$sfx/best.pt")
done
python -u scripts/decoder/benchmark/hedging_gain.py --out "\${GETKITE_RUNS}/hedging_gain_src10x" --systems "${SYS[@]}"
python -u scripts/decoder/benchmark/nearcall_benchmark.py --out "\${GETKITE_RUNS}/nearcall_src10x" --calls 3 --ref cf3e --systems "${SYS[@]}"
python - <<'P'
import sys; sys.path.insert(0, "scripts/decoder/benchmark")
from cf3f_gate import prim_heldout
a, b = prim_heldout("cf3i_src10x_hf"), prim_heldout("cf3e_long_hf")  # final step (select_final) vs CF-3e's selected step
print("prim_heldout mm  src10x", [round(x, 3) for x in a], " cf3e", [round(x, 3) for x in b], " diff", [round(x - y, 3) for x, y in zip(a, b)])
P
echo "== done $(date -u +%FT%TZ)"
