#!/bin/bash
# COPY of scripts/decoder/benchmark/run_widestart_eval.sh for Anushka's CF-3S wide seeds 0-2 (evaluation only). Changes, all
# listed in CHANGES.md: (1) the arm's run folders cf3f_widestart_hf_s3/_s4/_s5 are created here as SYMLINKS (inside the
# machine's local $GETKITE_RUNS only) to cf3s_wide_hf / _s1 / _s2, so the committed benchmark configs, external_hands_eval.py
# and gate logic run unchanged and pair CF-3S seed k with CF-3e seed k; (2) the arm needs only best.pt (Anushka's slim upload has no
# log.jsonl / DONE), CF-3e still needs all three; (3) the gate runs through cf3f_gate_cf3s.py, which reports Q4 as not
# computable instead of failing when the arm's training log is missing.
set -euo pipefail
for k in 0 1 2; do src=cf3s_wide_hf$([ $k = 0 ] || echo _s$k); dst=cf3f_widestart_hf_s$((k + 3))
  [ -f "$GETKITE_RUNS/$src/best.pt" ] || { echo "missing $src/best.pt" >&2; exit 2; }
  [ ! -e "$GETKITE_RUNS/$dst" ] || [ -L "$GETKITE_RUNS/$dst" ] || { echo "$dst exists and is not a symlink; refusing" >&2; exit 2; }
  ln -sfn "$GETKITE_RUNS/$src" "$GETKITE_RUNS/$dst"; echo "alias $dst -> $src"
done
for d in cf3e_long_hf cf3e_long_hf_s1 cf3e_long_hf_s2; do
  for f in best.pt log.jsonl DONE; do [ -f "$GETKITE_RUNS/$d/$f" ] || { echo "missing $d/$f" >&2; exit 2; }; done
done
sha256sum "$GETKITE_RUNS"/cf3f_widestart_hf_s{3,4,5}/best.pt "$GETKITE_RUNS"/cf3e_long_hf{,_s1,_s2}/best.pt | tee "$GETKITE_RUNS/cf3s_readout_ckpt_sha256.txt"
export PYTHONPATH=src${PYTHONPATH:+:$PYTHONPATH}
for c in "" _leapval105 _wide3x _leapval105_wide3x; do
  echo "== benchmark transfer_v1_cf3fwidestart$c $(date -u +%FT%TZ)"
  python -u scripts/decoder/benchmark/transfer_benchmark.py --config "configs/decoder/benchmark/transfer_v1_cf3fwidestart$c.json" --skip_crossbody
done
echo "== external hands $(date -u +%FT%TZ)"
python -u scripts/decoder/benchmark/external_hands_eval.py --out "${GETKITE_RUNS}/external_hands_cf3fwidestart" --arms cf3e cf3fwidestart
echo "== gate $(date -u +%FT%TZ)"
python -u scripts/decoder/benchmark/cf3s_readout/cf3f_gate_cf3s.py
echo "== done $(date -u +%FT%TZ)"
