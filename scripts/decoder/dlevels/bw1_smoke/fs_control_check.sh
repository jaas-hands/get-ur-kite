#!/bin/bash
# FS test (f) (docs/fs_finger_starts_proposal.md), on one g6e.xlarge (BW-1 trained on L40S): the flag-off port, each seed's FS
# config with start_open_frac 0 and BW-1's real schedule (total_steps 100000), stopped after step 1000, vs BW-1's own logged
# rows (runs/bw1_hf*/log.jsonl, steps 100-1000): max relative difference of train/loss, train/root, train/joint <= 1e-3.
# Pass -> the BW-1 100k raw checkpoints are the controls; fail -> fresh controls (reported). Env: GK, GKD, GETKITE_*, OUT.
set -uo pipefail
cd "$GK"; R=$GETKITE_RUNS/fsctl; mkdir -p "$R" "$OUT"; export PYTHONPATH="$GK/src:$GKD"
for sfx in "" _s1 _s2 _s3; do
  o=$R/off$sfx; rm -rf "$o"
  ( python -m getkite.decoder.train_joint --config configs/decoder/scratch/fs_hf$sfx.json --set start_open_frac=0.0 log_every=100 \
      ckpt_every=100000 out_dir=$o > "$OUT/off$sfx.stdout" 2>&1 ) &
  P=$!; until grep -qs '"step": 1000,' "$o/log.jsonl" || ! kill -0 $P 2>/dev/null; do sleep 1; done
  pkill -TERM -f "out_dir=$o"; wait $P; cp "$o/log.jsonl" "$OUT/off$sfx.log.jsonl"
  python - "$OUT/off$sfx.log.jsonl" "$GETKITE_RUNS/bw1_hf$sfx/log.jsonl" > "$OUT/f$sfx.json" <<'PY'
import json, sys
rows = lambda p: {r["step"]: r for r in map(json.loads, open(p)) if "train/loss" in r and 100 <= r["step"] <= 1000}
a, b = rows(sys.argv[1]), rows(sys.argv[2]); steps = sorted(set(a) & set(b))
keys = ("train/loss", "train/root", "train/joint")
rel = {k: max(abs(a[s][k] - b[s][k]) / max(abs(b[s][k]), 1e-12) for s in steps) for k in keys}
print(json.dumps({"steps": steps, "n_steps": len(steps), "max_rel": rel, "pass": len(steps) == 10 and max(rel.values()) <= 1e-3}, indent=1))
PY
done
python - "$OUT" > "$OUT/f_summary.json" <<'PY'
import json, sys
r = {s or "_s0": json.load(open(f"{sys.argv[1]}/f{s}.json")) for s in ("", "_s1", "_s2", "_s3")}
print(json.dumps({"per_seed": {k: {"pass": v["pass"], "max_rel": v["max_rel"]} for k, v in r.items()}, "pass": all(v["pass"] for v in r.values())}, indent=1))
PY
echo FS_CONTROL_CHECK_DONE
