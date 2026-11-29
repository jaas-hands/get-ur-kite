#!/bin/bash
#SBATCH -J kr-primx-data
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --constraint=avx2
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o slurm/logs/%x-%j.out
# Stage 0 data for the larger-data plan (docs/bigdata_proposal.md; CPU only). From the repo root:
#   sbatch -p default_partition --constraint=avx2 slurm/primx_data.sbatch
# 1. prim byte-identity check P0000-P0899 (new build vs $GETKITE_DATASET/prim/hands);
# 2. prim_x bodies X0000-X2499 -> $GETKITE_DATASET/prim_x/hands; prim bodies P0900-P1699 -> prim_more/hands;
# 3. records (kite_code, configs/decoder/primx/record_plan_*.json) -> */examples/kite_code;
# 4. per-hand validation (scripts/decoder/primx/validate_prim_x.py) -> $GETKITE_RUNS/prim_x_stage0/.
# Refuses to write into an existing output directory (never overwrites data).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; source slurm/env.sh
echo "host=$(hostname -s) start=$(date -Is)"
W=${SLURM_CPUS_PER_TASK:-16}
DS=$(cd "$GETKITE_DATASET/.." && pwd)
X=$GETKITE_DATASET/prim_x; M=$GETKITE_DATASET/prim_more; OUT=$GETKITE_RUNS/prim_x_stage0
mkdir -p "$OUT"
echo "dataset repo: $(git -C "$DS" rev-parse --abbrev-ref HEAD) $(git -C "$DS" rev-parse --short HEAD) dirty=$(git -C "$DS" status --porcelain -uno | wc -l)"
echo "gk-lag: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
step() { echo "=== $* $(date -Is)"; }

if [ "${SKIP_IDENTITY:-0}" != 1 ]; then
  step identity P0000-P0899
  "$GETKITE_PY" -u "$DS/scripts/check_prim_identity.py" --ids 0 900 --out "$OUT/prim_identity_P0000_P0899.json" | head -c 3000
fi
for d in "$X/hands" "$M/hands"; do
  [ -e "$d" ] && { echo "refusing: $d exists"; exit 1; }
done
step hands prim_x
"$GETKITE_PY" -u -m kite_data.build_prim hands --variant prim_x --start 0 --n 2500 --out "$X/hands" --workers "$W"
step hands prim_more
"$GETKITE_PY" -u -m kite_data.build_prim hands --start 900 --n 800 --out "$M/hands" --workers "$W"
for d in "$X/examples/kite_code" "$M/examples/kite_code"; do
  [ -e "$d" ] && { echo "refusing: $d exists"; exit 1; }
done
step records prim_x
"$GETKITE_PY" -u -m kite_data.build_prim records --hands "$X/hands" --out "$X/examples/kite_code" \
  --plan configs/decoder/primx/record_plan_prim_x.json --workers "$W"
step records prim_more
"$GETKITE_PY" -u -m kite_data.build_prim records --hands "$M/hands" --out "$M/examples/kite_code" \
  --plan configs/decoder/primx/record_plan_prim_more.json --workers "$W"
step validate prim_x
"$GETKITE_PY" -u scripts/decoder/primx/validate_prim_x.py --hands "$X/hands" --records "$X/examples/kite_code" \
  --plan configs/decoder/primx/record_plan_prim_x.json --out "$OUT/validation_prim_x.json"
step validate prim_more
"$GETKITE_PY" -u scripts/decoder/primx/validate_prim_x.py --hands "$M/hands" --records "$M/examples/kite_code" \
  --plan configs/decoder/primx/record_plan_prim_more.json --out "$OUT/validation_prim_more.json"
echo "end=$(date -Is)"
