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
check)
  getkite_require_cuda slurm/shadow_kite.sbatch check "$@"
  "$GETKITE_PY" -u scripts/eval_new_models/kite_shadow.py check "$1"
  ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "end=$(date -Is)"
