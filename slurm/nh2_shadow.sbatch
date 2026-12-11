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
# KITE row (amendment 2026-12-11): stages kiteprep, kitechecks, kiteruns (in that order; each only after the previous passes)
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
kiteprep)  # KITE row (amendment 2026-12-11): DRO Shadow assets (read-only copy), row descriptor, offline gate (B4 reproduced)
  # inside the sim root: KITE names cached surface files by the asset path relative to its root (checked: nh_shadow_right,
  # barrett, allegro and "shadow" resolve to the same keys with this folder added; only shadowhand_right gains a match)
  KA=$S/kite/assets; SRC=$G/get-ur-kite/third_party/KITE/assets/dro_urdf_robot/shadowhand; K=$OUT/kite_row; mkdir -p $K
  if [ ! -d $KA/dro_urdf_robot/shadowhand ]; then cp -a $SRC $KA/dro_urdf_robot/; fi
  ( cd $SRC && find . -type f | sort | xargs sha256sum ) > $K/assets_src.sha256
  ( cd $KA/dro_urdf_robot/shadowhand && find . -type f | sort | xargs sha256sum ) > $K/assets_copy.sha256
  cmp $K/assets_src.sha256 $K/assets_copy.sha256 || { echo "asset copy differs from source" >&2; exit 4; }
  BASE=$G/getkite_runs/leap_head/shadow-b0-trunk-200k/last.pt; HEAD=$G/getkite_runs/shadow_kite/b4/best_head.pt
  ( . $S/env.sh; export PYTHONPATH=$REPO/src; python -c "
import sys; from getkite.closed_loop.kite_shadow_adapter import make_descriptor; print(make_descriptor(*sys.argv[1:]))" \
      $S/ckpt/kite_b4.pt $BASE $HEAD $KA
    GETKITE_EXTERNAL=$G/external_assets python scripts/eval_new_models/kite_shadow.py eval $BASE --head $HEAD --name kite_b4 \
      --pool $G/external_assets/shadow_adapter/shadow_test_s20261202_n2000.npz --assets-dir $KA --device cpu --out $K/offline_gate.json
    python - $K/offline_gate.json docs/shadow_stage2/kite_b4.json <<'PY'
import json, sys
new, old = (json.load(open(p)) for p in sys.argv[1:])
assert new["pool_sha256"] == old["pool_sha256"], "different pool"
d = {m: {k: abs(new["results"][m][k] - old["results"][m][k]) for k in old["results"][m]} for m in old["results"]}
print("offline gate |new - Dec stage-2 B4|:", d)
sys.exit(0 if all(v <= 0.01 for x in d.values() for k, v in x.items() if k.endswith("_mm")) else "OFFLINE GATE FAILED")
PY
  ) ;;
kitechecks)  # F4 on shipped eps 0-4 and F3-K on shipped ep 5 for the KITE row
  C=$OUT/checks_kite; mkdir -p $C; export PA_ROOT=$S PA_OUT=$C BW1_JOB=nhs1 PA_DATA=$G/nh2_data
  for e in 0 1 2 3 4 5; do echo "shadow kite_b4 $e"; done | xargs -P 6 -L 1 bash -c 'bash scripts/closed_loop_sim/bw1/one.sh shipped "$0" "$1" "$2"'
  ( . $S/env.sh; export PYTHONPATH=$REPO/src:$PYTHONPATH GETKITE_EXTERNAL=$G/nh2_shadow_inputs
    python scripts/closed_loop_sim/check_kite_shadow_adapter.py --run $C/runs/shadow/kite_b4/5 ) > $C/f3k.log 2>&1 || true
  tail -25 $C/f3k.log; for e in 0 1 2 3 4 5; do echo "ep$e $(cat $C/runs/shadow/kite_b4/$e/done) $(tail -1 $C/runs/shadow/kite_b4/$e/run.log)"; done ;;
kiteruns)  # s11000000, the KITE row only (the GET rows ran Dec 8); only after kitechecks pass
  [ -f "$OUT/checks_kite/runs/shadow/kite_b4/5/kite_shadow_check.json" ] || { echo "no F3-K result" >&2; exit 3; }
  NH2_ROOT=$S NH2_OUT=$OUT NH2_DATA=$G/nh2_data NH2_JOBS=${NH2_JOBS:-16} GETKITE_MAIN=$G NH2_RUN_ROWS=kite_b4 NH2_QUEUE_TAG=kite_b4 \
    bash scripts/eval_new_models/nh2_local.sh run shadow ;;
*) echo "unknown stage $1"; exit 2 ;;
esac
echo "end=$(date -Is)"
