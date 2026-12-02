#!/bin/bash
# FS v2 port tests (docs/fs_finger_starts_proposal.md, amendment 2026-12-02 ~04:00) on a CPU box: (a) finger starts off
# (start_fs2_frac 0) == 23a5b00 over 200 steps; (b) (c) (e) fs2_tests.py; (d) resume equality with FS v2 on; plus an info run
# (FS v2 on, 200 steps: share in the logs). (b) needs KITE's robot_model env (pytorch3d): run locally (fs2_tests.py --only b). Env as pf_smoke.sh: GK (this commit), GK_OLD (a checkout of 23a5b00), GKD,
# GETKITE_*, KITE_ROOT, OUT.
set -uo pipefail
cd "$GK"; D=scripts/decoder/dlevels/bw1_smoke; R=$GETKITE_RUNS/fs2smoke; T=$R/cfg; mkdir -p "$R" "$OUT" $T
python - "$T" <<'PY'
import json, sys
c = json.load(open("configs/decoder/scratch/fs2_hf_s2.json"))
json.dump(c, open(f"{sys.argv[1]}/fs.json", "w"), indent=1)
json.dump(json.load(open("configs/decoder/scratch/bw1_hf_s2.json")), open(f"{sys.argv[1]}/bw1.json", "w"), indent=1)
PY
tj() { local name=$1 code=$2; shift 2; echo "[$(date -u +%T)] run $name ($code)"; ( cd "$code" && PYTHONPATH="$code/src:$GKD" python -m getkite.decoder.train_joint "$@" ) > "$OUT/$name.stdout" 2>&1; echo "rc=$?" >> "$OUT/$name.stdout"; cp "$R/$name/log.jsonl" "$OUT/$name.log.jsonl" 2>/dev/null; }
C=(total_steps=200 log_every=10 ckpt_every=1000 eval_every=100000)
# (a) flag-off: 23a5b00 on BW-1's config vs this commit on the FS config with start_open_frac 0, and on BW-1's config; floor: old twice
tj A_old1 "$GK_OLD" --config $T/bw1.json --set "${C[@]}" out_dir=$R/A_old1
tj A_old2 "$GK_OLD" --config $T/bw1.json --set "${C[@]}" out_dir=$R/A_old2
tj A_new_off "$GK" --config $T/fs.json --set start_fs2_frac=0.0 "${C[@]}" out_dir=$R/A_new_off
tj A_new_bw1 "$GK" --config $T/bw1.json --set "${C[@]}" out_dir=$R/A_new_bw1
for p in "A_old1 A_old2" "A_old1 A_new_off" "A_old1 A_new_bw1"; do set -- $p; PYTHONPATH="$GK/src:$GKD" python $D/compare_logs.py "$OUT/$1.log.jsonl" "$OUT/$2.log.jsonl" 200 > "$OUT/a_${1}_vs_${2}.json"; done
# info: FS on, 200 steps
tj FS_on "$GK" --config $T/fs.json --set "${C[@]}" out_dir=$R/FS_on
python - "$OUT/FS_on.log.jsonl" > "$OUT/fs_on_shares.json" <<'PY'
import json, sys
r = [x for x in map(json.loads, open(sys.argv[1])) if "train/loss" in x]
n = sum(x["train/fs_n"] for x in r)
print(json.dumps({"rows": len(r), "batch": 256, "finger_start_share": n / (256 * len(r)), "fs_loss_first_last": [r[0]["train/fs"], r[-1]["train/fs"]],
                  "loss_first_last": [r[0]["train/loss"], r[-1]["train/loss"]]}, indent=1))
PY
# (b) (c) (e)
( PYTHONPATH="$GK/src:$GKD" python $D/fs2_tests.py $T/fs.json "$OUT/fs2_tests.json" --skip b ) > "$OUT/fs2_tests.stdout" 2>&1; echo "rc=$?" >> "$OUT/fs2_tests.stdout"
# (d) resume equality, finger starts on
EC=(--config $T/fs.json --set total_steps=60 log_every=10 ckpt_every=20 eval_every=1000)
tj E_full "$GK" "${EC[@]}" out_dir=$R/E_full
( cd "$GK" && PYTHONPATH="$GK/src:$GKD" python -m getkite.decoder.train_joint "${EC[@]}" out_dir=$R/E_int > "$OUT/E_int_part1.stdout" 2>&1 ) &
EP=$!; until grep -qs '"step": 30,' "$R/E_int/log.jsonl" || ! kill -0 $EP 2>/dev/null; do sleep 0.2; done
pkill -TERM -f "out_dir=$R/E_int"; wait $EP; cp "$R/E_int/last.pt" "$R/E_int_stop.pt"
tj E_int "$GK" "${EC[@]}" out_dir=$R/E_int
python - "$R" > "$OUT/d_resume.json" 2>&1 <<'PY'
import json, sys, torch
R = sys.argv[1]; L = lambda p: torch.load(p, map_location="cpu", weights_only=False)
f, i, s = L(f"{R}/E_full/last.pt"), L(f"{R}/E_int/last.pt"), L(f"{R}/E_int_stop.pt")
rows = lambda p: {r["step"]: r for r in map(json.loads, open(p)) if "train/loss" in r}
rf, ri = rows(f"{R}/E_full/log.jsonl"), rows(f"{R}/E_int/log.jsonl")
after = [k for k in sorted(ri) if k > s["step"]]
md = lambda a, b: max(float((a[k].float() - b[k].float()).abs().max()) for k in a if a[k].is_floating_point())
keys = [k for k in ("train/loss", "train/motion", "train/fs", "train/fs_n") if k in rf[after[0]]]
d = {k: max(abs(ri[j][k] - rf[j][k]) for j in after) for k in keys}
out = {"stopped_at_step": s["step"], "resumed_final_step": i["step"], "full_final_step": f["step"], "rows_after_resume": after,
       "max_abs_diff_after_resume": d, "lr_equal": all(ri[j]["lr"] == rf[j]["lr"] for j in after),
       "final_raw_max_abs": md(i["model"], f["model"]), "final_ema_max_abs": md(i["ema"], f["ema"])}
out["pass"] = i["step"] == f["step"] and all(v == 0 for v in d.values()) and out["lr_equal"] and out["final_raw_max_abs"] == 0 and out["final_ema_max_abs"] == 0
print(json.dumps(out, indent=1))
PY
python - "$OUT" > "$OUT/SUMMARY.json" <<'PY'
import json, sys
O = sys.argv[1]; J = lambda f: json.load(open(f"{O}/{f}"))
a = {k: J(f"a_A_old1_vs_{k}.json") for k in ("A_old2", "A_new_off", "A_new_bw1")}
t = J("fs2_tests.json"); d = J("d_resume.json")
s = {"a": {k: v for k, v in a.items()}, "b_pass": t.get("b_pass"), "c_pass": t.get("c_pass"), "e_pass": t.get("e_pass"), "d_pass": d.get("pass"),
     "info": J("fs_on_shares.json")}
print(json.dumps(s, indent=1))
PY
echo FS2_SMOKE_DONE
