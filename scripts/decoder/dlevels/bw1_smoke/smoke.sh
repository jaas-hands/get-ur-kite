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
# CF2-teacher sanity (her code, 3 CF2 teachers, alpha 0.5, wide off)
tj "$GKH" CF2 --config "$HER" --set 'distill_teachers=["${GETKITE_RUNS}/cf2_long_hf/best.pt","${GETKITE_RUNS}/cf2_long_hf_s1/best.pt","${GETKITE_RUNS}/cf2_long_hf_s2/best.pt"]' distill_alpha=0.5 "${COMMON[@]}" out_dir=$R/CF2
# (b) wide on: the BW-1 config as launched (only steps/logging shortened)
tj "$GK" W1 --config "$OURS" --set "snapshot_steps=[200]" eval_every=100 "${COMMON[@]}" out_dir=$R/W1
PYTHONPATH="$GK/src:$GKD" python $D/check_wide.py "$OURS" > "$OUT/b_wide.json" 2>&1; echo "rc=$?" >> "$OUT/b_wide.json"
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
