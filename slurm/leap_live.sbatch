#!/bin/bash
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o slurm/logs/%x-%j.out
# docs/leap_live_plan.md on the cluster (CPU only). Sim root ~/GRILL/leap_sim (a copy of nh2_sim's kite/ with the same KITE patch,
# registry holding only the 5 LEAP hands); staged hands ~/GRILL/leap_nh_inputs (stage_leap_nh.py).
# Submit from a frozen snapshot ~/GRILL/evals-snap/<sha> with EXPECT_COMMIT=<sha>:
#   sbatch -p default_partition --requeue -J leap-setup    slurm/leap_live.sbatch setup      # make_kite_hands.py for the 5 hands
#   sbatch -p default_partition --requeue --mem=400G -J leap-artifact slurm/leap_live.sbatch artifact
#   sbatch -p default_partition --requeue -J leap-checks   slurm/leap_live.sbatch checks     # F1-F4 + entry, shipped eps 0-5
#   sbatch -p default_partition --requeue -c 32 -J leap-runs slurm/leap_live.sbatch runs <hands...>   # s13000000, entered hands
#   (one job per hand is fine: each job runs only its own queue file, queue_<hands>.txt)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
if [ -n "${EXPECT_COMMIT:-}" ] && [ "$(git rev-parse --short=7 HEAD)" != "${EXPECT_COMMIT:0:7}" ]; then
  echo "REFUSED: checkout is $(git rev-parse --short HEAD), job was submitted for $EXPECT_COMMIT" >&2; exit 9; fi
G=$HOME/GRILL; S=$G/leap_sim; IN=$G/leap_nh_inputs; OUT=$G/getkite_runs/leap_live; mkdir -p "$OUT"; REPO=$PWD
HANDS=(leapnom leapfs leapjc leapgeo leapcomb); A=$OUT/leap_kite_artifacts.json
echo "host=$(hostname -s) start=$(date -Is) stage=$1 commit=$(git rev-parse --short HEAD)"
case $1 in
setup)
  ( cd $S/kite && . $S/env.sh && python $REPO/scripts/closed_loop_sim/newhand/make_kite_hands.py $S/kite $IN /nonexistent /nonexistent "${HANDS[@]}" ) ;;
artifact)
  [ -e "$A" ] && { echo "REFUSED: $A exists" >&2; exit 2; }
  ( cd $S/kite && . $S/env.sh && OMP_NUM_THREADS=8 python $REPO/scripts/closed_loop_sim/newhand/build_kite_artifacts.py $A $(printf 'nh_%s_right ' "${HANDS[@]}") )
  cat $A ;;
checks)
  [ -f "$A" ] || { echo "no artifact manifest $A" >&2; exit 3; }
  python3 - "$A" "$S/kite" <<'PY'
import hashlib, json, sys
from pathlib import Path
for k, e in json.load(open(sys.argv[1])).items():
    p = Path(sys.argv[2]) / e["path"]; got = hashlib.sha256(p.read_bytes()).hexdigest()
    sys.exit(f"{k}: artifact sha256 {got} != manifest") if got != e["sha256"] else print(k, "artifact ok", got[:16])
PY
  NH2_ROOT=$S NH2_OUT=$OUT NH2_DATA=$G/leap_data NH2_CHECK_HANDS="${HANDS[*]}" NH2_CHECKS_OUT=$OUT/checks NH2_EXT=$IN \
    NH2_CHECK_JOB=leapc NH2_JOBS=${NH2_JOBS:-16} GETKITE_MAIN=$G bash scripts/eval_new_models/nh2_local.sh checks ;;
runs)
  shift; [ $# -gt 0 ] || { echo "name the entered hands" >&2; exit 2; }
  [ -f "$OUT/checks/checks.json" ] || { echo "no checks.json: run the checks first" >&2; exit 3; }
  NH2_ROOT=$S NH2_OUT=$OUT NH2_DATA=$G/leap_data NH2_SET=13000000 NH2_RUN_JOB=leap13 NH2_QUEUE_TAG="$(IFS=_; echo "$*")" \
    NH2_RUN_ROWS="cf3e_s0 bnew_tail_s1 bw1_s2 rt1_s0" NH2_JOBS=${NH2_JOBS:-24} GETKITE_MAIN=$G \
    bash scripts/eval_new_models/nh2_local.sh run "$@" ;;
*) echo "unknown stage $1"; exit 2 ;;
esac
echo "end=$(date -Is)"
