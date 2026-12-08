#!/bin/bash
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o slurm/logs/%x-%j.out
# docs/nh2_live_plan.md Part C (Shadow live) on the cluster (CPU only; Simon 2026-12-08: all of Shadow on the cluster).
# Sim root ~/GRILL/nh2_sim_shadow (Shadow files byte-equal to the laptop build, registry with nh_shadow_right only).
# Submit from a frozen snapshot ~/GRILL/evals-snap/<sha> with EXPECT_COMMIT=<sha>:
#   sbatch -p default_partition --requeue -J nh2c-artifact slurm/nh2_shadow.sbatch artifact
#   sbatch -p default_partition --requeue -J nh2c-checks -d afterok:<artifact job> slurm/nh2_shadow.sbatch checks
#   sbatch -p default_partition --requeue -c 32 -J nh2c-runs slurm/nh2_shadow.sbatch runs      # only after the checks pass
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
if [ -n "${EXPECT_COMMIT:-}" ] && [ "$(git rev-parse --short=7 HEAD)" != "${EXPECT_COMMIT:0:7}" ]; then
  echo "REFUSED: checkout is $(git rev-parse --short HEAD), job was submitted for $EXPECT_COMMIT" >&2; exit 9; fi
G=$HOME/GRILL; S=$G/nh2_sim_shadow; OUT=$G/getkite_runs/nh2_shadow; mkdir -p "$OUT"; REPO=$PWD
A=$OUT/shadow_kite_artifact.json
echo "host=$(hostname -s) start=$(date -Is) stage=$1 commit=$(git rev-parse --short HEAD)"
case $1 in
artifact)
  [ -e "$A" ] && { echo "REFUSED: $A exists" >&2; exit 2; }
  ( cd $S/kite && . $S/env.sh && OMP_NUM_THREADS=8 python $REPO/scripts/closed_loop_sim/newhand/build_kite_artifacts.py $A nh_shadow_right )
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
  NH2_ROOT=$S NH2_OUT=$OUT NH2_DATA=$G/nh2_data NH2_CHECK_HANDS=shadow NH2_CHECKS_OUT=$OUT/checks NH2_EXT=$G/nh2_shadow_inputs \
    NH2_JOBS=${NH2_JOBS:-12} GETKITE_MAIN=$G bash scripts/eval_new_models/nh2_local.sh checks ;;
runs)
  [ -f "$OUT/checks/checks.json" ] || { echo "no checks.json: run the checks first" >&2; exit 3; }
  NH2_ROOT=$S NH2_OUT=$OUT NH2_DATA=$G/nh2_data NH2_JOBS=${NH2_JOBS:-24} GETKITE_MAIN=$G \
    bash scripts/eval_new_models/nh2_local.sh run shadow ;;
*) echo "unknown stage $1"; exit 2 ;;
esac
echo "end=$(date -Is)"
