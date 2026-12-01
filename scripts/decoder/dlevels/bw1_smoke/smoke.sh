#!/bin/bash
# BW-1 smoke (docs/bw1_proposal.md), on one L40S box set up by infra/aws/bw1_smoke_userdata.sh. Env: GK (bw1-train checkout),
# GKH (db0677e checkout, unmodified), GETKITE_* / KITE_ROOT, OUT (results dir). Writes OUT/summary.json and per-step logs.
set -uo pipefail
cd "$GK"; D=scripts/decoder/dlevels/bw1_smoke; R=$GETKITE_RUNS/smoke; mkdir -p "$R" "$OUT"
COMMON=(total_steps=200 log_every=10 ckpt_every=1000)
tj() { local code=$1 name=$2; shift 2; echo "[$(date -u +%T)] run $name"; ( cd "$code" && PYTHONPATH="$code/src:$GKD" python -m getkite.decoder.train_joint "$@" ) > "$OUT/$name.stdout" 2>&1; echo "rc=$?" >> "$OUT/$name.stdout"; cp "$R/$name/log.jsonl" "$OUT/$name.log.jsonl" 2>/dev/null; }
HER="$GKH/configs/decoder/scratch/s2_bnew_x3200_hf.json"; OURS="$GK/configs/decoder/scratch/bw1_hf.json"
# (d) data paths
PYTHONPATH="$GK/src:$GKD" python $D/check_paths.py configs/decoder/scratch/bw1_hf*.json > "$OUT/d_paths.txt" 2>&1; echo "rc=$?" >> "$OUT/d_paths.txt"
# (a') her unmodified code (twice: GPU noise floor) vs ours, distillation off, wide off
tj "$GKH" H1 --config "$HER" --set distill_teachers=null "${COMMON[@]}" out_dir=$R/H1
tj "$GKH" H2 --config "$HER" --set distill_teachers=null "${COMMON[@]}" out_dir=$R/H2
tj "$GK" B0 --config "$OURS" --set start_wide_frac=0.0 start_wide_scale=1.0 monitor_wide=false snapshot_steps=null "${COMMON[@]}" out_dir=$R/B0
# ours with the monitor and snapshots ON (wide off): additions must not change the trajectory; (c) snapshots at 100 and 200
tj "$GK" B1 --config "$OURS" --set start_wide_frac=0.0 start_wide_scale=1.0 "snapshot_steps=[100,200]" eval_every=100 "${COMMON[@]}" out_dir=$R/B1
# (b) wide on: the BW-1 config as launched (only steps/logging shortened)
tj "$GK" W1 --config "$OURS" --set "snapshot_steps=[200]" eval_every=100 "${COMMON[@]}" out_dir=$R/W1
PYTHONPATH="$GK/src:$GKD" python $D/check_wide.py "$OURS" > "$OUT/b_wide.json" 2>&1; echo "rc=$?" >> "$OUT/b_wide.json"
# (e) auto-resume: E_full uninterrupted vs E_int stopped by SIGTERM after step 30 (train_joint saves last.pt and exits), then
# resumed in the same run dir to the same total; step, optimizer, LR schedule, EMA and RNG streams must carry over
EC=(--config "$OURS" --set total_steps=60 log_every=10 ckpt_every=20 eval_every=1000 "snapshot_steps=[]")
tj "$GK" E_full "${EC[@]}" out_dir=$R/E_full
( cd "$GK" && PYTHONPATH="$GK/src:$GKD" python -m getkite.decoder.train_joint "${EC[@]}" out_dir=$R/E_int > "$OUT/E_int_part1.stdout" 2>&1 ) &
EP=$!; until grep -qs '"step": 30,' "$R/E_int/log.jsonl" || ! kill -0 $EP 2>/dev/null; do sleep 0.2; done
pkill -TERM -f "out_dir=$R/E_int" ; wait $EP; echo "part1 rc=$? stopped at $(python -c "import torch;print(torch.load('$R/E_int/last.pt',map_location='cpu',weights_only=False)['step'])")" >> "$OUT/E_int_part1.stdout"
cp "$R/E_int/last.pt" "$R/E_int_stop.pt"
tj "$GK" E_int "${EC[@]}" out_dir=$R/E_int
PYTHONPATH="$GK/src:$GKD" python - "$R" > "$OUT/e_resume.json" 2>&1 <<'PY'
import json, sys, torch
R = sys.argv[1]; L = lambda p: torch.load(p, map_location="cpu", weights_only=False)
f, i, s = L(f"{R}/E_full/last.pt"), L(f"{R}/E_int/last.pt"), L(f"{R}/E_int_stop.pt")
rows = lambda p: {r["step"]: r for r in map(json.loads, open(p)) if "train/loss" in r}
rf, ri = rows(f"{R}/E_full/log.jsonl"), rows(f"{R}/E_int/log.jsonl")
after = [k for k in sorted(ri) if k > s["step"]]
md = lambda a, b: max(float((a[k].float() - b[k].float()).abs().max()) for k in a if a[k].is_floating_point())
out = {"stopped_at_step": s["step"], "stop_ckpt_has": sorted(k for k in s if k in ("opt", "sched", "ema", "rng", "step")),
       "resumed_final_step": i["step"], "full_final_step": f["step"],
       "sched_last_epoch_equal": i["sched"]["last_epoch"] == f["sched"]["last_epoch"],
       "rows_after_resume": after, "loss_after_resume_max_abs_diff": max(abs(ri[k]["train/loss"] - rf[k]["train/loss"]) for k in after),
       "lr_after_resume_equal": all(ri[k]["lr"] == rf[k]["lr"] for k in after),
       "final_raw_max_abs_diff": md(i["model"], f["model"]), "final_ema_max_abs_diff": md(i["ema"], f["ema"]),
       "ema_differs_from_raw": md(i["ema"], i["model"]) > 0}
print(json.dumps(out, indent=1))
PY
for p in "H1 H2" "H1 B0" "H1 B1" "B0 B1"; do set -- $p; python $D/compare_logs.py "$OUT/$1.log.jsonl" "$OUT/$2.log.jsonl" 200 > "$OUT/a_${1}_vs_${2}.json" 2>&1; done
ls -la $R/B1 $R/W1 > "$OUT/c_files.txt"
PYTHONPATH="$GK/src:$GKD" python - "$R/B1" "$R/W1" > "$OUT/c_snapshots.json" 2>&1 <<'PY'
import json, sys, torch
out = {}
for d in sys.argv[1:]:
    for s in (100, 200):
        for w in ("raw", "ema"):
            p = f"{d}/snap_{s}_{w}.pt"
            try:
                ck = torch.load(p, map_location="cpu", weights_only=False); out[p] = {"step": ck["step"], "weights": ck.get("weights"), "n_tensors": len(ck["model"])}
            except FileNotFoundError: out[p] = "absent"
    try:
        a = torch.load(f"{d}/snap_200_raw.pt", map_location="cpu", weights_only=False)["model"]; b = torch.load(f"{d}/snap_200_ema.pt", map_location="cpu", weights_only=False)["model"]
        l = torch.load(f"{d}/last.pt", map_location="cpu", weights_only=False)
        out[d + ":raw200==last.model"] = all(torch.equal(a[k], l["model"][k]) for k in a); out[d + ":ema200==last.ema"] = all(torch.equal(b[k], l["ema"][k]) for k in b)
        out[d + ":ema!=raw"] = any(not torch.equal(a[k], b[k]) for k in a if a[k].is_floating_point())
    except Exception as e: out[d + ":compare"] = repr(e)
print(json.dumps(out, indent=1))
PY
# monitoring basis (CF-3S wide final) and the B-new reference (bnew_tail_s0)
PYTHONPATH="$GK/src:$GKD" python $D/eval_basis.py "$OURS" "$OUT/basis.json" cf3s_s0='${GETKITE_RUNS}/cf3s_wide_hf/best.pt' \
  cf3s_s1='${GETKITE_RUNS}/cf3s_wide_hf_s1/best.pt' cf3s_s2='${GETKITE_RUNS}/cf3s_wide_hf_s2/best.pt' bnew_tail_s0='${GETKITE_RUNS}/bnew_tail_s0/best.pt' > "$OUT/basis.stdout" 2>&1
echo "rc=$?" >> "$OUT/basis.stdout"
echo SMOKE_DONE
