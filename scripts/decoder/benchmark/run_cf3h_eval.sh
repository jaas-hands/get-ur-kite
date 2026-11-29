#!/bin/bash
# Full readout for the CF-3h tail fine-tune (docs/cf3h_tail_finetune.md), one job on one GPU, from the repo root:
#   bash scripts/decoder/benchmark/run_cf3h_eval.sh
# 1. transfer benchmark, both arms AND CF-3e in the same run: near-goal starts (standard pools + Shadow, 105 held-out LEAP),
#    then the same records with starts at 3x KITE noise;
# 2. step-saturation check (Barrett val, LEAP 105, Wuji; starts at 0.5-8x KITE noise), both arms, CF-3e and KITE's decoder;
# 3. repeated calls toward a fixed goal (8 calls from 1x / 3x starts; reported) and external hands (7), near-goal (reported);
# 4. the predeclared gate (cf3h_gate.py).
# Needs under $GETKITE_RUNS: best.pt, log.jsonl and DONE of cf3h_{tail,ctrl}_hf{,_s1,_s2} and cf3e_long_hf{,_s1,_s2}.
set -euo pipefail
for d in cf3h_tail_hf cf3h_tail_hf_s1 cf3h_tail_hf_s2 cf3h_ctrl_hf cf3h_ctrl_hf_s1 cf3h_ctrl_hf_s2 cf3e_long_hf cf3e_long_hf_s1 cf3e_long_hf_s2; do
  for f in best.pt log.jsonl DONE; do [ -f "$GETKITE_RUNS/$d/$f" ] || { echo "missing $d/$f" >&2; exit 2; }; done
done
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
for c in "" _leapval105 _wide3x _leapval105_wide3x; do
  echo "== benchmark transfer_v1_cf3h$c $(date -u +%FT%TZ)"
  python -u scripts/decoder/benchmark/transfer_benchmark.py --config "configs/decoder/benchmark/transfer_v1_cf3h$c.json" --skip_crossbody
done
echo "== step saturation $(date -u +%FT%TZ)"
SYS=()
for s in 0 1 2; do
  sfx=""; [ "$s" = 0 ] || sfx="_s$s"
  SYS+=("cf3e_s$s=\${GETKITE_RUNS}/cf3e_long_hf$sfx/best.pt" "cf3htail_s$s=\${GETKITE_RUNS}/cf3h_tail_hf$sfx/best.pt"
        "cf3hctrl_s$s=\${GETKITE_RUNS}/cf3h_ctrl_hf$sfx/best.pt")
done
python -u scripts/decoder/benchmark/step_saturation.py --out "\${GETKITE_RUNS}/step_saturation_cf3h" --systems "${SYS[@]}"
echo "== repeated calls (reported) $(date -u +%FT%TZ)"
python -u scripts/decoder/benchmark/multicall_check.py --out "\${GETKITE_RUNS}/multicall_cf3h" --systems "${SYS[@]}"
echo "== episode-55 offline replay (reported) $(date -u +%FT%TZ)"
python -u scripts/decoder/closed_loop/replay_ep55.py --out "\${GETKITE_RUNS}/replay_ep55_cf3h" --systems "${SYS[@]}"
python -u scripts/decoder/closed_loop/replay_ep55.py --out "\${GETKITE_RUNS}/replay_ep55_cf3h_perfect" --tracking perfect --systems "${SYS[@]}"
echo "== external hands $(date -u +%FT%TZ)"
python -u scripts/decoder/benchmark/external_hands_eval.py --out "\${GETKITE_RUNS}/external_hands_cf3h" --arms cf3e cf3htail cf3hctrl
echo "== gate $(date -u +%FT%TZ)"
python -u scripts/decoder/benchmark/cf3h_gate.py
echo "== done $(date -u +%FT%TZ)"
