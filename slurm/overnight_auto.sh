#!/bin/bash
# Overnight automation (2026-11-29, user-approved: "automate through Stage 1 only"; pushes approved: "push both when they're
# ready"). Runs on the login node with nohup, independent of any Claude session:
#   nohup bash slurm/overnight_auto.sh > slurm/logs/overnight_auto.out 2>&1 &
# A. EMA smoke (job 221623): logged training losses must be identical for orig code / new code EMA off / new code EMA on, and
#    ema_best.pt must exist. PASS -> commit (EMA code + configs + Stage-1 configs/scripts/chain) and push getting-kite-universal
#    (never main) + read-only clean-merge check. FAIL -> write STAGE0_STOP.json (the training code is suspect) and stop.
# B. Stage-0 checks job (221164) finishes: load_test.json must exist without an error. All other Stage-0 rules were reviewed
#    in-session before this script was started (recorded in STAGE0_REVIEW.json). PASS -> push the dataset repo's prim-x branch
#    (never main) and write STAGE0_GO.json; FAIL -> STAGE0_STOP.json. slurm/s1_chain.sh (started separately) waits on these files.
set -uo pipefail
cd "$(dirname "$0")/.."; source slurm/env.sh
LOG=slurm/logs/overnight_auto.log
G=$GETKITE_RUNS/prim_x_stage0
GITID=(-c user.name="Anushka Vijay" -c user.email="anushka.s.vijay@gmail.com")
say() { echo "$(date -Is) $*" >> "$LOG"; }
stop() { say "STOP: $1"; printf '{"pass": false, "reason": "%s", "time": "%s"}\n' "$1" "$(date -Is)" > "$G/STAGE0_STOP.json"; exit 0; }
say "start"
# ---- A. EMA smoke
while squeue -h -j 221623 2>/dev/null | grep -q .; do sleep 60; done
R=$("$GETKITE_PY" - <<'EOF'
import json, os
R = os.environ["GETKITE_RUNS"]
def rows(d):
    p = f"{R}/{d}/log.jsonl"
    if not os.path.exists(p): return None
    return [(r["step"], r["train/loss"], r["train/motion"]) for r in map(json.loads, open(p)) if "train/loss" in r]
a, b, c = rows("smoke_ema_origcode"), rows("smoke_ema_off"), rows("smoke_ema_on")
ok = bool(a) and a == b == c and len(a) >= 12 and os.path.exists(f"{R}/smoke_ema_on/ema_best.pt")
print(("PASS" if ok else "FAIL") + f" rows={len(a or [])},{len(b or [])},{len(c or [])} orig==off={a == b} off==on={b == c}")
EOF
)
say "EMA smoke: $R"
case "$R" in PASS*) ;; *) stop "EMA smoke failed ($R)";; esac
git add src/getkite/decoder/train_joint.py scripts/decoder/benchmark/external_hands_eval.py scripts/decoder/dlevels/make_cf3e_ema.py \
  configs/decoder/scratch/cf3e_ema_hf*.json scripts/decoder/primx/make_stage1.py scripts/decoder/primx/stage1_readout.py \
  configs/decoder/scratch/s1_*_hf*.json configs/decoder/benchmark/transfer_v1_stage1*.json slurm/s1_chain.sh slurm/overnight_auto.sh
git "${GITID[@]}" commit -q -m "EMA tracking (ema_decay, tracking only; smoke: losses identical with tracking off/on and vs previous code), CF-3e+EMA configs; big-run Stage 1 teacher ladder configs, readout (decision rule fixed before launch), chain" \
  || stop "commit failed"
git push -q origin getting-kite-universal || stop "push of getting-kite-universal failed"
git fetch -q origin main && git merge-tree --write-tree origin/main HEAD > /dev/null && say "clean-merge check (read-only) vs origin/main: clean" \
  || say "clean-merge check (read-only) vs origin/main: CONFLICT (not blocking; reported)"
say "pushed getting-kite-universal $(git log --oneline -1)"
# ---- B. Stage-0 load test
while squeue -h -j 221164 2>/dev/null | grep -q .; do sleep 60; done
[ -f "$G/load_test.json" ] || stop "load_test.json missing after the checks job ended"
L=$("$GETKITE_PY" -c "import json,sys; d=json.load(open('$G/load_test.json')); s=json.dumps(d).lower(); print('FAIL' if ('error' in d or 'traceback' in s or '\"ok\": false' in s) else 'PASS', s[:400])")
say "load test: $L"
case "$L" in PASS*) ;; *) stop "load test failed";; esac
( cd ../get-ur-kite-dataset && git push -q origin prim-x ) || stop "push of prim-x failed"
say "pushed get-ur-kite-dataset prim-x $(cd ../get-ur-kite-dataset && git log --oneline -1)"
printf '{"pass": true, "time": "%s", "review": "STAGE0_REVIEW.json", "load_test": "PASS"}\n' "$(date -Is)" > "$G/STAGE0_GO.json"
say "STAGE0_GO written; s1_chain.sh launches Stage 1"
