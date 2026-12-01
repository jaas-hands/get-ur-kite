#!/bin/bash
# BW-1 part 2 tests (docs/bw1_part2_proposal.md "Tests before any run"), base = bnew_tail_s0 (test base only).
# Env as smoke.sh: GK, GKD, GETKITE_*, KITE_ROOT, OUT. Writes OUT/cl_summary files.
set -uo pipefail
cd "$GK"; D=scripts/decoder/dlevels/bw1_smoke; R=$GETKITE_RUNS/clsmoke; mkdir -p "$R" "$OUT"; T=$R/cfg; mkdir -p $T
export PYTHONPATH="$GK/src:$GKD"
python - "$T" <<'PY'
import json, sys, importlib.util
spec = importlib.util.spec_from_file_location("m", "scripts/decoder/dlevels/make_bw1_cl.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
src = json.load(open("configs/decoder/scratch/bw1_hf.json"))
c = m.make(src, "clt", "${GETKITE_RUNS}/bnew_tail_s0/best.pt", 0); json.dump(c, open(f"{sys.argv[1]}/clt.json", "w"), indent=1)
p = {k: v for k, v in c.items() if not k.startswith("cl_")}; json.dump(p, open(f"{sys.argv[1]}/plain.json", "w"), indent=1)
PY
tj() { local name=$1; shift; echo "[$(date -u +%T)] run $name"; python -m getkite.decoder.train_joint "$@" > "$OUT/$name.stdout" 2>&1; echo "rc=$?" >> "$OUT/$name.stdout"; cp "$R/$name/log.jsonl" "$OUT/$name.log.jsonl" 2>/dev/null; }
C=(total_steps=200 log_every=10 ckpt_every=1000 eval_every=100000)
# test 1: unroll off (cl keys present, cl_unroll_k=1) == plain fine-tune (no cl keys), same base and seed; + floor (plain twice)
tj P1 --config $T/plain.json --set "${C[@]}" out_dir=$R/P1
tj P2 --config $T/plain.json --set "${C[@]}" out_dir=$R/P2
tj U1 --config $T/clt.json --set cl_unroll_k=1 "${C[@]}" out_dir=$R/U1
for p in "P1 P2" "P1 U1"; do set -- $p; python $D/compare_logs.py "$OUT/$1.log.jsonl" "$OUT/$2.log.jsonl" 200 > "$OUT/t1_${1}_vs_${2}.json"; done
grep -h "^init from" "$OUT/P1.stdout" "$OUT/U1.stdout" > "$OUT/t1_init.txt"
# CL on (K=3), 200 steps: logs cl_motion_2/3, speed
tj K3 --config $T/clt.json --set "${C[@]}" out_dir=$R/K3
# tests 2-4
python $D/cl_tests.py $T/clt.json "$OUT/t234.json" > "$OUT/t234.stdout" 2>&1; echo "rc=$?" >> "$OUT/t234.stdout"
# test 5: resume equality with CL on (K=3): uninterrupted vs SIGTERM at step >= 30 then resumed, 60 steps
EC=(--config $T/clt.json --set total_steps=60 log_every=10 ckpt_every=20 eval_every=1000)
tj E_full "${EC[@]}" out_dir=$R/E_full
( python -m getkite.decoder.train_joint "${EC[@]}" out_dir=$R/E_int > "$OUT/E_int_part1.stdout" 2>&1 ) &
EP=$!; until grep -qs '"step": 30,' "$R/E_int/log.jsonl" || ! kill -0 $EP 2>/dev/null; do sleep 0.2; done
pkill -TERM -f "out_dir=$R/E_int"; wait $EP; cp "$R/E_int/last.pt" "$R/E_int_stop.pt"
tj E_int "${EC[@]}" out_dir=$R/E_int
python - "$R" > "$OUT/t5_resume.json" 2>&1 <<'PY'
import json, sys, torch
R = sys.argv[1]; L = lambda p: torch.load(p, map_location="cpu", weights_only=False)
f, i, s = L(f"{R}/E_full/last.pt"), L(f"{R}/E_int/last.pt"), L(f"{R}/E_int_stop.pt")
rows = lambda p: {r["step"]: r for r in map(json.loads, open(p)) if "train/loss" in r}
rf, ri = rows(f"{R}/E_full/log.jsonl"), rows(f"{R}/E_int/log.jsonl")
after = [k for k in sorted(ri) if k > s["step"]]
md = lambda a, b: max(float((a[k].float() - b[k].float()).abs().max()) for k in a if a[k].is_floating_point())
keys = [k for k in ("train/loss", "train/cl_motion_2", "train/cl_motion_3", "train/cl_n") if k in rf[after[0]]]
print(json.dumps({"stopped_at_step": s["step"], "stop_ckpt_has_cgen": s["rng"].get("cgen") is not None, "resumed_final_step": i["step"],
    "full_final_step": f["step"], "rows_after_resume": after,
    "max_abs_diff_after_resume": {k: max(abs(ri[j][k] - rf[j][k]) for j in after) for k in keys},
    "lr_equal": all(ri[j]["lr"] == rf[j]["lr"] for j in after), "final_raw_max_abs": md(i["model"], f["model"]),
    "final_ema_max_abs": md(i["ema"], f["ema"])}, indent=1))
PY
echo CL_SMOKE_DONE
