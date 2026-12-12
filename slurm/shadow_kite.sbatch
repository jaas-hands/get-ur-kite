#!/bin/bash
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --requeue
#SBATCH -o slurm/logs/%x-%j.out
# docs/shadow_offline_plan.md stage 3 on the cluster: KITE heads for Shadow. Submit from the repo root with
#   export GETKITE_PY=... KITE_ROOT=<KITE checkout with assets/dro_urdf_robot/shadowhand>   (install_kite_dro_hand.py)
#   sbatch -p default_partition -J shadow-assets --gres=none -t 02:00:00 slurm/shadow_kite.sbatch assets
#   sbatch -p gpu -J shadow-b4 slurm/shadow_kite.sbatch b4 <3b-1 KITE checkpoint>      # 3b-2 = B4-Shadow, resumable
#   sbatch -p gpu -J shadow-eval -t 01:00:00 slurm/shadow_kite.sbatch eval <name> <KITE checkpoint> [<head.pt>]
# (3b-1 itself is slurm/leap_head.sbatch with GETKITE_B0_HAND=shadowhand_right.)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; source slurm/env.sh
# Snapshot guard (2026-12-02): jobs run from a frozen per-commit checkout; refuse if it is not the commit submitted, or if the
# shared KITE checkout moved. Submit with EXPECT_COMMIT=<short sha> from ~/GRILL/evals-snap/<sha>.
if [ -n "${EXPECT_COMMIT:-}" ] && [ "$(git rev-parse --short=7 HEAD)" != "${EXPECT_COMMIT:0:7}" ]; then
  echo "REFUSED: checkout is $(git rev-parse --short HEAD), job was submitted for $EXPECT_COMMIT" >&2; exit 9; fi
[ "$(git -C "$KITE_ROOT" rev-parse --short=7 HEAD)" = 1361595 ] || { echo "REFUSED: KITE_ROOT is not at 1361595" >&2; exit 9; }
STAGE=$1; shift
OUT=$GETKITE_RUNS/shadow_kite
mkdir -p "$OUT"
echo "host=$(hostname -s) start=$(date -Is) stage=$STAGE commit=$(git rev-parse --short HEAD) extra=$*"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} WANDB_MODE=disabled
AD=$GETKITE_EXTERNAL/shadow_adapter
check() { echo "$2  $1" | sha256sum -c - || { echo "SHA256 mismatch: $1" >&2; exit 1; }; }
case $STAGE in
assets)  # same files as the laptop (identity: CF-3e reproduction on the laptop, docs/shadow_offline_plan.md)
  bash scripts/decoder/external_hands/fetch_assets.sh
  "$GETKITE_PY" scripts/decoder/shadow/make_shadow_urdf.py
  [ -f "$AD/shadow_eval.npz" ] || "$GETKITE_PY" -u scripts/decoder/shadow/make_shadow_records.py
  check "$AD/shadow_hand_right_extended.urdf" 68601abd85bf89abbd51d0c12ec7ea7359183b253a80fefdb25d4a6a2ad48ba6
  check "$AD/shadow_surface_template_n4096.pt" 02b40c19a2a3d7fc4d3f2a63a050f60c9f379f674f28ce6674ec1991d0d64d44
  sha256sum "$AD/shadow_eval.npz"
  [ -f "$AD/shadow_test_s20261202_n2000.npz" ] || "$GETKITE_PY" -u scripts/eval_new_models/make_shadow_test_records.py
  check "$AD/shadow_test_s20261202_n2000.npz" 48de0be11b4c6ebd40daa39e59e876f6ae4e0cc46954e09f495a1b6244580ca3
  "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py gen --n 200000 --seed 20261203
  ;;
b4)
  CK=$1; shift
  getkite_require_cuda slurm/shadow_kite.sbatch b4 "$CK" "$@"
  getkite_run_forwarding "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py train "$CK" --out "$OUT/b4" --trunk --epochs 20 "$@"
  ;;
eval)
  NAME=$1; CK=$2; HEAD=${3:-}
  getkite_require_cuda slurm/shadow_kite.sbatch eval "$@"
  "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py eval "$CK" ${HEAD:+--head "$HEAD"} --name "$NAME" \
    --out "$OUT/eval/${NAME}_stage1.json"
  ;;
b3)  # 3c: B3-Shadow, N = 1000 / 4000 / 16000 in one job (LEAP's B3 recipe), from the 3b-1 checkpoint
  CK=$1; shift
  getkite_require_cuda slurm/shadow_kite.sbatch b3 "$CK" "$@"
  B3OUT=${B3_OUT:-$OUT/b3}  # B3_N / B3_OUT / B3_MINUTES: one N per job (parallel jobs), or a smoke test elsewhere
  for N in ${B3_N:-1000 4000 16000}; do
    [ -f "$B3OUT/b3_${N}.json" ] && { echo "== B3 train=$N done, skipped"; continue; }
    "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py b3 "$CK" --train $N --out "$B3OUT" --minutes "${B3_MINUTES:-40}" "$@"
  done
  ;;
b3big)  # amendment 2026-12-11 (docs/shadow_offline_plan.md): B3-Shadow on all 190k B4 training records, scored on
         # the stage-1 records (as the eval stage) and once on the stage-2 records as the added row kite_b3_190000
  CK=$1; shift
  getkite_require_cuda slurm/shadow_kite.sbatch b3big "$CK" "$@"
  P=$AD/shadow_test_s20261202_n2000.npz; check "$P" 48de0be11b4c6ebd40daa39e59e876f6ae4e0cc46954e09f495a1b6244580ca3
  [ -e "$OUT/stage2/kite_b3_190000.json" ] && { echo "REFUSED: kite_b3_190000 was already read out" >&2; exit 9; }
  [ -f "$OUT/b3/b3_190000.json" ] || "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py b3 "$CK" --train 190000 \
    --out "$OUT/b3" --minutes 40 "$@"
  "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py eval "$CK" --head "$OUT/b3/b3_190000_head.pt" \
    --name kite_b3_190000 --out "$OUT/eval/kite_b3_190000_stage1.json"
  "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py eval "$CK" --head "$OUT/b3/b3_190000_head.pt" \
    --name kite_b3_190000 --pool "$P" --out "$OUT/stage2/kite_b3_190000.json"
  ;;
b3big60)  # amendment 2026-12-11 19:58: b3big with a 60 min budget, own folder b3_60min, added row kite_b3_190000_60min
  CK=$1; shift
  getkite_require_cuda slurm/shadow_kite.sbatch b3big60 "$CK" "$@"
  P=$AD/shadow_test_s20261202_n2000.npz; check "$P" 48de0be11b4c6ebd40daa39e59e876f6ae4e0cc46954e09f495a1b6244580ca3
  [ -e "$OUT/stage2/kite_b3_190000_60min.json" ] && { echo "REFUSED: kite_b3_190000_60min was already read out" >&2; exit 9; }
  [ -f "$OUT/b3_60min/b3_190000.json" ] || "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py b3 "$CK" --train 190000 \
    --out "$OUT/b3_60min" --minutes 60 "$@"
  "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py eval "$CK" --head "$OUT/b3_60min/b3_190000_head.pt" \
    --name kite_b3_190000_60min --out "$OUT/eval/kite_b3_190000_60min_stage1.json"
  "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py eval "$CK" --head "$OUT/b3_60min/b3_190000_head.pt" \
    --name kite_b3_190000_60min --pool "$P" --out "$OUT/stage2/kite_b3_190000_60min.json"
  ;;
stage2)  # docs/shadow_offline_plan.md stage 2: the single readout on the fresh records, every row, once
  P=$AD/shadow_test_s20261202_n2000.npz; check "$P" 48de0be11b4c6ebd40daa39e59e876f6ae4e0cc46954e09f495a1b6244580ca3
  [ -e "$OUT/stage2/get_rows.json" ] && { echo "REFUSED: stage 2 was already read out" >&2; exit 9; }
  mkdir -p "$OUT/stage2"
  getkite_require_cuda slurm/shadow_kite.sbatch stage2 "$@"
  bash scripts/fetch_checkpoints.sh 'eval/*' 'cf3e_long_hf*'
  "$GETKITE_PY" -u scripts/eval_new_models/run_new_family_eval.py --pool "$P" --out "$OUT/stage2/get_rows.json"
  CK=$GETKITE_RUNS/leap_head/shadow-b0-trunk-200k/last.pt
  "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py eval "$CK" --name kite_3b1 --pool "$P" --out "$OUT/stage2/kite_3b1.json"
  "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py eval "$CK" --head "$OUT/b4/best_head.pt" --name kite_b4 --pool "$P" --out "$OUT/stage2/kite_b4.json"
  for N in 1000 4000 16000; do
    "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py eval "$CK" --head "$OUT/b3/b3_${N}_head.pt" --name kite_b3_$N --pool "$P" --out "$OUT/stage2/kite_b3_$N.json"
  done
  ;;
check)
  getkite_require_cuda slurm/shadow_kite.sbatch check "$@"
  "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py check "$1"
  ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "end=$(date -Is)"
