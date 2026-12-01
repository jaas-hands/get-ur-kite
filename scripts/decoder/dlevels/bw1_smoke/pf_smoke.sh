#!/bin/bash
# BW-1 part 3 PF tests 1-4 (docs/bw1_part3_proposal.md) on the real PF config (bw1pf_s2: base bw1_hf_s2 snap_100000_raw).
# Env as smoke.sh: GK, GKD, GETKITE_*, KITE_ROOT, OUT; EXT_TJ = the extender's train_joint.py (373f97e) for test 2.
set -uo pipefail
cd "$GK"; D=scripts/decoder/dlevels/bw1_smoke; R=$GETKITE_RUNS/pfsmoke; T=$R/cfg; mkdir -p "$R" "$OUT" $T
export PYTHONPATH="$GK/src:$GKD"
python - "$T" <<'PY'
import json, sys
c = json.load(open("configs/decoder/scratch/bw1pf_s2.json"))
json.dump(c, open(f"{sys.argv[1]}/pf.json", "w"), indent=1)
json.dump({k: v for k, v in c.items() if not k.startswith("start_tail_")}, open(f"{sys.argv[1]}/plain.json", "w"), indent=1)
PY
tj() { local name=$1; shift; echo "[$(date -u +%T)] run $name"; python -m getkite.decoder.train_joint "$@" > "$OUT/$name.stdout" 2>&1; echo "rc=$?" >> "$OUT/$name.stdout"; cp "$R/$name/log.jsonl" "$OUT/$name.log.jsonl" 2>/dev/null; }
C=(total_steps=200 log_every=10 ckpt_every=1000 eval_every=100000)
# test 1: tail off (tail keys present, start_tail_frac null) == plain fine-tune (no tail keys); + floor (plain twice)
tj P1 --config $T/plain.json --set "${C[@]}" out_dir=$R/P1
tj P2 --config $T/plain.json --set "${C[@]}" out_dir=$R/P2
tj U1 --config $T/pf.json --set start_tail_frac=null "${C[@]}" out_dir=$R/U1
for p in "P1 P2" "P1 U1"; do set -- $p; python $D/compare_logs.py "$OUT/$1.log.jsonl" "$OUT/$2.log.jsonl" 200 > "$OUT/t1_${1}_vs_${2}.json"; done
grep -h "^init from" "$OUT/P1.stdout" "$OUT/U1.stdout" > "$OUT/t1_init.txt"
# tail on, 200 steps (info: tail fraction, mean multiplier and weight in the logs)
tj TAIL --config $T/pf.json --set "${C[@]}" out_dir=$R/TAIL
# check: the actual bw1pf_s2 config (init_ckpt set, start_tail_frac 0.2) draws the tail. Batch-level logs (20 rows x 256):
# tail_frac ~0.2; tail-only mean multiplier (from the batch mean) ~ (8-1)/ln 8 = 3.366 (log-uniform [1, 8]); batch weight mean
# ~ 0.8 + 0.2 * E[1/m^2] = 0.8 + 0.2 * (1 - 1/64) / (2 ln 8) = 0.8 + 0.2 * 0.2367 = 0.847
python - "$OUT/TAIL.log.jsonl" > "$OUT/t_tail_drawn.json" <<'PY'
import json, math, sys
r = [x for x in map(json.loads, open(sys.argv[1])) if "train/loss" in x]
f = sum(x["train/tail_frac"] for x in r) / len(r); mb = sum(x["train/tail_mult_mean"] for x in r) / len(r)
wb = sum(x["train/tail_weight_mean"] for x in r) / len(r)
mt = (mb - (1 - f)) / f; e_m = 7 / math.log(8); e_w = 0.8 + 0.2 * (1 - 1 / 64) / (2 * math.log(8))
ok = abs(f - 0.2) < 0.03 and abs(mt - e_m) < 0.25 and abs(wb - (1 - f + f * (1 - 1 / 64) / (2 * math.log(8)))) < 0.02
print(json.dumps({"rows": len(r), "tail_frac_mean": f, "tail_only_mult_mean": mt, "expected_tail_mult_mean": e_m,
                  "batch_weight_mean": wb, "expected_batch_weight_mean_at_0.2": e_w, "pass": ok}, indent=1))
PY
# tests 2-3
python $D/pf_tests.py $T/pf.json "$EXT_TJ" "$OUT/t23.json" > "$OUT/t23.stdout" 2>&1; echo "rc=$?" >> "$OUT/t23.stdout"
# test 4: resume equality with the tail on
EC=(--config $T/pf.json --set total_steps=60 log_every=10 ckpt_every=20 eval_every=1000)
tj E_full "${EC[@]}" out_dir=$R/E_full
( python -m getkite.decoder.train_joint "${EC[@]}" out_dir=$R/E_int > "$OUT/E_int_part1.stdout" 2>&1 ) &
EP=$!; until grep -qs '"step": 30,' "$R/E_int/log.jsonl" || ! kill -0 $EP 2>/dev/null; do sleep 0.2; done
pkill -TERM -f "out_dir=$R/E_int"; wait $EP; cp "$R/E_int/last.pt" "$R/E_int_stop.pt"
tj E_int "${EC[@]}" out_dir=$R/E_int
python - "$R" > "$OUT/t4_resume.json" 2>&1 <<'PY'
import json, sys, torch
R = sys.argv[1]; L = lambda p: torch.load(p, map_location="cpu", weights_only=False)
f, i, s = L(f"{R}/E_full/last.pt"), L(f"{R}/E_int/last.pt"), L(f"{R}/E_int_stop.pt")
rows = lambda p: {r["step"]: r for r in map(json.loads, open(p)) if "train/loss" in r}
rf, ri = rows(f"{R}/E_full/log.jsonl"), rows(f"{R}/E_int/log.jsonl")
after = [k for k in sorted(ri) if k > s["step"]]
md = lambda a, b: max(float((a[k].float() - b[k].float()).abs().max()) for k in a if a[k].is_floating_point())
keys = [k for k in ("train/loss", "train/motion", "train/tail_frac", "train/tail_mult_mean", "train/tail_weight_mean") if k in rf[after[0]]]
print(json.dumps({"stopped_at_step": s["step"], "resumed_final_step": i["step"], "full_final_step": f["step"], "rows_after_resume": after,
    "max_abs_diff_after_resume": {k: max(abs(ri[j][k] - rf[j][k]) for j in after) for k in keys},
    "lr_equal": all(ri[j]["lr"] == rf[j]["lr"] for j in after), "final_raw_max_abs": md(i["model"], f["model"]),
    "final_ema_max_abs": md(i["ema"], f["ema"])}, indent=1))
PY
echo PF_SMOKE_DONE
