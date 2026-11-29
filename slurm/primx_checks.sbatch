#!/bin/bash
#SBATCH -J kr-primx-checks
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --constraint=avx2
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o slurm/logs/%x-%j.out
# Stage 0 checks on the generated prim_x / prim_more bodies (CPU only; after slurm/primx_data.sbatch). From the repo root:
#   sbatch -p default_partition --constraint=avx2 slurm/primx_checks.sbatch
# rule-E frame check (hard stop), Stage-0 statistics + contact sheet, decoder load test -> $GETKITE_RUNS/prim_x_stage0/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; source slurm/env.sh
echo "host=$(hostname -s) start=$(date -Is) gk-lag=$(git rev-parse --short HEAD)"
OUT=$GETKITE_RUNS/prim_x_stage0
echo "=== frame check $(date -Is)"
"$GETKITE_PY" -u scripts/decoder/primx/frame_check_prim_x.py --out "$OUT/frame_check.json"
echo "=== stats $(date -Is)"
"$GETKITE_PY" -u scripts/decoder/primx/stage0_stats.py --out_dir "$OUT"
echo "=== load test $(date -Is)"
"$GETKITE_PY" -u scripts/decoder/primx/load_test.py --out "$OUT/load_test.json"
echo "end=$(date -Is)"
