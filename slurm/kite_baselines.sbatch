#!/bin/bash
#SBATCH -J kite-baselines
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
# The KITE-head baselines on the team dataset (docs/training_plan.md, section 1), one stage per job.
# Submit all of them with slurm/submit_kite_baselines.sh, which sets resources and dependencies per stage.
# Data regime: $GETKITE_LEAP_REGIME (default kite_code, the records the team's decoder is scored on); it is used for the
# official test examples and for the examples generated here. Non-kite regimes get their own folders (suffix _<regime>).
#   check   the data is current (splits.json = the dataset code's splits; every test hand has 2,000 records) + a SHA256
#           manifest of the test files, to compare with the copy CF-3e was scored on (CPU only)
#   testdata  only if the team's kite_code files cannot be copied: generate test + train (G4 uses the nominal hand's) with the dataset's own command
#           (kite_data.generate --regime kite_code, as its scripts/slurm/gen_kite_code.sbatch; CPU only)
#   gen     examples with the dataset's code: 1M nominal (B0-ds), 16k per B3 hand, 200k per B4 hand (CPU only)
#   b0ds    B0-ds at scale: the LEAP head from the laptop's b0-trunk, 1M dataset examples, trunk trained
#   matrix  B0-ds, clamped, B1, B2 on all hands of the four test splits, all 2,000 examples per hand; G4
#   b3      array task i: B3 on line i of b3_hands.txt, 1k / 4k / 16k examples, val-selected, official test
#   b3big   array task i: B3 on line i of b4_hands.txt with B4's 200k examples (amendment 2026-12-11)
#   b3big60 as b3big, 60 min budget, into b3_200k_60min/ (amendment 2026-12-11 19:58)
#   b4      array task i: B4 on line i of b4_hands.txt (B1 head of B0-ds retrained on 200k examples, trunk too)
#           (a hand whose test.json exists is skipped; --b4-all in the submit script: the 12 B3 hands)
# Inputs:  $GETKITE_RUNS/leap_head/init/b0-trunk/{last.pt,dataset_meta.pt}  (copied from the laptop)
# Outputs: data in $GETKITE_DATA/leap_head<sfx>/, runs in $GETKITE_RUNS/leap_head/cluster<sfx>/ (sfx = _kite_code;
#          $GETKITE_BASELINES_OUT overrides it). Rerunning a stage resumes: b0ds/b4 from resume.pt, b3 skips finished runs.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; source slurm/env.sh
STAGE=$1; shift
export GETKITE_LEAP_REGIME=${GETKITE_LEAP_REGIME:-kite_code}
SFX=$([ "$GETKITE_LEAP_REGIME" = kite ] || echo "_$GETKITE_LEAP_REGIME")
DATA=$GETKITE_DATA/leap_head$SFX
OUT=${GETKITE_BASELINES_OUT:-$GETKITE_RUNS/leap_head/cluster$SFX}  # the laptop runner sets another
INIT=${GETKITE_B0DS_INIT:-$GETKITE_RUNS/leap_head/init/b0-trunk/last.pt}
B0DS=$OUT/b0-ds/best.pt
# the dataset's hands and test examples (LeapSplit reads GETKITE_LEAP_DATA, default: the submodule's data/)
[ -z "${GETKITE_LEAP_DATA:-}" ] && [ -d "$GETKITE_DATASET/hands" ] && export GETKITE_LEAP_DATA=$GETKITE_DATASET
mkdir -p "$DATA" "$OUT"
TASK=${SLURM_ARRAY_TASK_ID:-0}
echo "host=$(hostname -s) start=$(date -Is) stage=$STAGE task=$TASK data=${GETKITE_LEAP_DATA:-submodule} regime=$GETKITE_LEAP_REGIME extra=$*"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
case $STAGE in check|testdata|gen) ;; *) getkite_require_cuda slurm/kite_baselines.sbatch "$STAGE" "$@" ;; esac

line() { sed -n "$((TASK + 1))p" "$1"; }   # "split hand" of this array task

case $STAGE in
check)
  "$GETKITE_PY" -u scripts/check_leap_data.py --manifest "$OUT/leap_data_manifest.json" "$@"
  ;;
testdata)
  LD=${GETKITE_LEAP_DATA:-$GETKITE_REPO/third_party/get-ur-kite-dataset/data}
  # kite_data.generate reads the dataset checkout's own data/splits.json: rewrite it from the current split code first
  (cd "$GETKITE_REPO/third_party/get-ur-kite-dataset" && "$GETKITE_PY" -m kite_data.splits)
  cmp -s "$GETKITE_REPO/third_party/get-ur-kite-dataset/data/splits.json" "$LD/splits.json" \
    || cp -v "$GETKITE_REPO/third_party/get-ur-kite-dataset/data/splits.json" "$LD/splits.json"
  "$GETKITE_PY" -u -m kite_data.generate --regime "$GETKITE_LEAP_REGIME" --hands "$LD/hands" --out "$LD/examples/$GETKITE_LEAP_REGIME" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" --splits test_finger_subset test_combined test_joint_count test_geometry train "$@"
  ;;
gen)
  "$GETKITE_PY" -u scripts/gen_kite_head_data.py --out "$DATA" --regime "$GETKITE_LEAP_REGIME" --workers "${SLURM_CPUS_PER_TASK:-8}" "$@"
  ;;
b0ds)
  [ -f "$INIT" ] || { echo "missing $INIT (copy the laptop's b0-trunk checkpoint, see submit_kite_baselines.sh)"; exit 1; }
  "$GETKITE_PY" -u scripts/train_kite_head_dataset.py "$INIT" --data "$DATA/nominal" --out "$OUT/b0-ds" \
    --epochs 20 --trunk --resume "$@"
  # G4 side check on the nominal hand's official train examples; its failure must not cancel the stages after b0ds
  "$GETKITE_PY" -u scripts/eval_kite_head.py "$B0DS" --max-examples 2000 --out "$OUT/b0-ds.g4.json" 2>&1 | tail -20 \
    || echo "G4 eval failed (needs examples/$GETKITE_LEAP_REGIME/train of the nominal hand); B0-ds itself is fine"
  ;;
matrix)
  "$GETKITE_PY" -u scripts/eval_kite_baselines.py "$B0DS" --per-hand 2000 --modes b1 b2 clamped \
    --out "$OUT/b0-ds.baselines.json" "$@" | grep -E "^test_|Error|Trace"
  ;;
b3)
  read -r SPLIT HAND <<< "$(line "$DATA/b3_hands.txt")"
  for N in 1000 4000 16000; do
    [ -f "$OUT/b3/${HAND}_${N}.json" ] && { echo "== B3 $HAND train=$N done, skipped"; continue; }
    echo "== B3 $HAND ($SPLIT) train=$N $(date +%T)"
    "$GETKITE_PY" -u scripts/finetune_kite_head.py "$B0DS" "$HAND" --split "$SPLIT" --data "$DATA/b3" \
      --train $N --val 500 --eval 2000 --minutes 40 --lr 1e-5 --out "$OUT/b3/${HAND}_${N}.json" "$@"
  done
  ;;
b3big)  # amendment 2026-12-11 (docs/training_plan.md): B3's recipe on B4's 200k training examples, line i of b4_hands.txt
  read -r SPLIT HAND <<< "$(line "$DATA/b4_hands.txt")"
  N=200000; F="$OUT/b3_200k/${HAND}_${N}.json"
  [ -f "$F" ] && { echo "== B3-200k $HAND done, skipped"; exit 0; }
  echo "== B3-200k $HAND ($SPLIT) train=$N $(date +%T)"
  "$GETKITE_PY" -u scripts/finetune_kite_head.py "$B0DS" "$HAND" --split "$SPLIT" --data "$DATA/b4" \
    --train $N --val 500 --eval 2000 --minutes 40 --lr 1e-5 --out "$F" "$@"
  ;;
b3big60)  # amendment 2026-12-11 19:58 (docs/training_plan.md): b3big with a 60 min budget, own output folder
  read -r SPLIT HAND <<< "$(line "$DATA/b4_hands.txt")"
  N=200000; F="$OUT/b3_200k_60min/${HAND}_${N}.json"
  [ -f "$F" ] && { echo "== B3-200k-60min $HAND done, skipped"; exit 0; }
  echo "== B3-200k-60min $HAND ($SPLIT) train=$N $(date +%T)"
  "$GETKITE_PY" -u scripts/finetune_kite_head.py "$B0DS" "$HAND" --split "$SPLIT" --data "$DATA/b4" \
    --train $N --val 500 --eval 2000 --minutes 60 --lr 1e-5 --out "$F" "$@"
  ;;
b4)
  read -r SPLIT HAND <<< "$(line "$DATA/b4_hands.txt")"
  [ -f "$OUT/b4/$HAND/test.json" ] && { echo "== B4 $HAND done, skipped"; exit 0; }
  "$GETKITE_PY" -u scripts/train_kite_head_dataset.py "$B0DS" --hand "$HAND" --mode b1 --trunk \
    --data "$DATA/b4" --test-split "$SPLIT" --epochs 20 --out "$OUT/b4/$HAND" --resume "$@"
  ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "end=$(date -Is)"
