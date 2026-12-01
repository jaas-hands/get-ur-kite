# CF-3S wide readout: what differs from the committed wide-start readout (evaluation only)

The committed files are NOT edited: run_widestart_eval.sh, cf3f_gate.py, external_hands_eval.py, transfer_benchmark.py and the four
configs/decoder/benchmark/transfer_v1_cf3fwidestart*.json. The differences are:

1. Arm checkpoints. On the readout machine only, `$GETKITE_RUNS/cf3f_widestart_hf_s3 -> cf3s_wide_hf`, `_s4 -> cf3s_wide_hf_s1`,
   `_s5 -> cf3s_wide_hf_s2` (symlinks). The committed configs and external_hands_eval.py therefore score Anushka's seed k as
   `cf3fwidestart_s{k}` against `cf3e_s{k}`. The S3 runs cf3f_widestart_hf_s3..s5 are not read, resumed or written; the machine
   never syncs them.
2. Input check (run_widestart_eval_cf3s.sh). The arm needs only best.pt, because Anushka's upload is slim: best.pt + config.json,
   with no log.jsonl and no DONE. CF-3e still needs best.pt, log.jsonl and DONE. The resolved sha256 of all six best.pt are written
   to cf3s_readout_ckpt_sha256.txt. Full diff: run_widestart_eval.diff.
3. Gate (cf3f_gate_cf3s.py). It imports the committed cf3f_gate.py unchanged and calls its readout(), prim_heldout() and show().
   The W1/W2 lines are copied verbatim from its main(). Q4 (held-out generated bodies from the training log at the selected
   checkpoint) needs the arm's DONE + log.jsonl; when they are missing, Q4 is reported as not computable (prim=None). The committed
   readout() then leaves Q4 out and sets "pass" False by construction. "pass_determinable" is False in that case. CF-3e's
   own Q4 values are reported. Output: cf3s_wide_gate.json (not cf3f_widestart_gate.json).
