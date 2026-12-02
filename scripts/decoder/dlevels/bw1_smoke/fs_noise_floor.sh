#!/bin/bash
# FS noise floor (docs/fs_finger_starts_proposal.md, Amendment 2026-12-02 ~02:32; evidence for the log, no pass / fail):
# BW-1's own code (a2d1998) and config bw1_hf_s2 (BW-1's real schedule, total_steps 100000), run TWICE on the same
# g6e.xlarge, each stopped after step 1000; the same max-relative-difference table as test (f) (train/loss, train/root,
# train/joint at steps 100-1000) for run 1 vs run 2, and each run vs BW-1's logged bw1_hf_s2 rows; plus whether every
# logged value at step 100 is equal. Env: GK_A2D (a2d1998 checkout), GKD, GETKITE_*, OUT.
set -uo pipefail
cd "$GK_A2D"; [ "$(git rev-parse --short=7 HEAD)" = a2d1998 ] || { echo "GK_A2D is not a2d1998"; exit 2; }
R=$GETKITE_RUNS/fsnf; mkdir -p "$R" "$OUT"; export PYTHONPATH="$GK_A2D/src:$GKD"
for k in 1 2; do
  o=$R/run$k; rm -rf "$o"
  ( python -m getkite.decoder.train_joint --config configs/decoder/scratch/bw1_hf_s2.json --set log_every=100 \
      ckpt_every=100000 out_dir=$o > "$OUT/run$k.stdout" 2>&1 ) &
  P=$!; until grep -qs '"step": 1000,' "$o/log.jsonl" || ! kill -0 $P 2>/dev/null; do sleep 1; done
  pkill -TERM -f "out_dir=$o"; wait $P; cp "$o/log.jsonl" "$OUT/run$k.log.jsonl"
done
python - "$OUT/run1.log.jsonl" "$OUT/run2.log.jsonl" "$GETKITE_RUNS/bw1_hf_s2/log.jsonl" > "$OUT/noise_floor.json" <<'PY'
import json, sys
rows = lambda p: {r["step"]: r for r in map(json.loads, open(p)) if "train/loss" in r and 100 <= r["step"] <= 1000}
r1, r2, bw = (rows(p) for p in sys.argv[1:4]); keys = ("train/loss", "train/root", "train/joint")
def cmp(a, b):
    steps = sorted(set(a) & set(b))
    rel = {k: max(abs(a[s][k] - b[s][k]) / max(abs(b[s][k]), 1e-12) for s in steps) for k in keys}
    s100 = 100 in a and 100 in b and all(a[100][k] == b[100][k] for k in a[100] if k.startswith("train/") and k in b[100])
    return {"n_steps": len(steps), "max_rel": rel, "max_rel_all": max(rel.values()), "step100_all_logged_equal": s100}
print(json.dumps({"code": "a2d1998", "config": "bw1_hf_s2", "run1_vs_run2_same_box": cmp(r1, r2),
                  "run1_vs_bw1_log": cmp(r1, bw), "run2_vs_bw1_log": cmp(r2, bw)}, indent=1))
PY
cat "$OUT/noise_floor.json"; echo FS_NOISE_FLOOR_DONE
