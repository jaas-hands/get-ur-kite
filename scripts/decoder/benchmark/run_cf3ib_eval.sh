#!/bin/bash
# Readout for CF-3i arm (B) cf3i_tailteach (docs/cf3i_proposal.md), one GPU job, from the repo root:
#   bash scripts/decoder/benchmark/run_cf3ib_eval.sh
# 1. transfer benchmark: (A), CF-3e and the CF-3h tail / ctrl in the same run; near-goal (N2, T1) and 3x starts (W1, W2);
# 2. near-goal accuracy after 3 calls (N1); 3. step saturation (S1, S2; keep-up / no-runaway reported);
# 4. reported: multicall (8 calls), the ep55 replay (fitted + perfect), external hands; 5. the gate (cf3i_gate.py).
set -euo pipefail
RUNS="cf3i_tailteach_hf cf3i_tailteach_hf_s1 cf3i_tailteach_hf_s2 cf3h_tail_hf cf3h_tail_hf_s1 cf3h_tail_hf_s2 cf3h_ctrl_hf cf3h_ctrl_hf_s1 cf3h_ctrl_hf_s2 cf3e_long_hf cf3e_long_hf_s1 cf3e_long_hf_s2"
for d in $RUNS; do
  for f in best.pt log.jsonl DONE; do [ -f "$GETKITE_RUNS/$d/$f" ] || { echo "missing $d/$f" >&2; exit 2; }; done
done
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
for c in "" _leapval105 _wide3x _leapval105_wide3x; do
  echo "== benchmark transfer_v1_cf3ib$c $(date -u +%FT%TZ)"
  python -u scripts/decoder/benchmark/transfer_benchmark.py --config "configs/decoder/benchmark/transfer_v1_cf3ib$c.json" --skip_crossbody
done
SYS=()
for s in 0 1 2; do
  sfx=""; [ "$s" = 0 ] || sfx="_s$s"
  SYS+=("cf3e_s$s=\${GETKITE_RUNS}/cf3e_long_hf$sfx/best.pt" "cf3itailteach_s$s=\${GETKITE_RUNS}/cf3i_tailteach_hf$sfx/best.pt"
        "cf3htail_s$s=\${GETKITE_RUNS}/cf3h_tail_hf$sfx/best.pt" "cf3hctrl_s$s=\${GETKITE_RUNS}/cf3h_ctrl_hf$sfx/best.pt")
done
echo "== near-goal after 3 calls (N1) $(date -u +%FT%TZ)"
python -u scripts/decoder/benchmark/nearcall_benchmark.py --out "\${GETKITE_RUNS}/nearcall_cf3ib" --calls 3 --ref cf3e --systems "${SYS[@]}"
echo "== step saturation $(date -u +%FT%TZ)"
python -u scripts/decoder/benchmark/step_saturation.py --out "\${GETKITE_RUNS}/step_saturation_cf3ib" --systems "${SYS[@]}"
echo "== reported: hedging gain g and contacts-only accuracy sz $(date -u +%FT%TZ)"
python -u scripts/decoder/benchmark/hedging_gain.py --out "\${GETKITE_RUNS}/hedging_gain_cf3ib" --systems "${SYS[@]}"
echo "== reported: multicall, ep55 replay, external hands $(date -u +%FT%TZ)"
python -u scripts/decoder/benchmark/multicall_check.py --out "\${GETKITE_RUNS}/multicall_cf3ib" --systems "${SYS[@]}"
python -u scripts/decoder/closed_loop/replay_ep55.py --out "\${GETKITE_RUNS}/replay_ep55_cf3ib" --systems "${SYS[@]}"
python -u scripts/decoder/closed_loop/replay_ep55.py --out "\${GETKITE_RUNS}/replay_ep55_cf3ib_perfect" --tracking perfect --systems "${SYS[@]}"
python -u scripts/decoder/benchmark/external_hands_eval.py --out "\${GETKITE_RUNS}/external_hands_cf3ib" --arms cf3e cf3itailteach cf3htail cf3hctrl
echo "== gate $(date -u +%FT%TZ)"
python -u scripts/decoder/benchmark/cf3i_gate.py tailteach
echo "== done $(date -u +%FT%TZ)"
