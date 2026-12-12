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
kiteprep)  # KITE row on nominal LEAP (amendment 2026-12-12): name-resolution check, leaphand assets into the sim root
  # (KITE keys surface files by root-relative path), descriptor, G1 (B0-ds's G4 result reproduced through this root)
  K=$OUT/kite_row; mkdir -p $K; SRC=$G/get-ur-kite/third_party/KITE/assets/dro_urdf_robot/leaphand
  if [ ! -d $S/kite/assets/dro_urdf_robot/leaphand ]; then
    T=$(mktemp -d $G/tmp_resolve.XXXX); for d in $S/kite/assets/*; do ln -s $d $T/; done; rm $T/dro_urdf_robot; mkdir $T/dro_urdf_robot
    cp -a $S/kite/assets/dro_urdf_robot/* $T/dro_urdf_robot/; cp -a $SRC $T/dro_urdf_robot/
    ( . $S/env.sh; cd $S/kite && python - $T <<'PY'
import sys
from pathlib import Path
from robot_model.robot_model import discover_robot_assets, resolve_robot_model_name, DEFAULT_ASSETS_DIR
A0, A1 = Path(DEFAULT_ASSETS_DIR), Path(sys.argv[1]); m0, m1 = discover_robot_assets(A0), discover_robot_assets(A1)
bad = []
for n in ["nh_leapnom_right", "nh_leapfs_right", "nh_leapjc_right", "nh_leapgeo_right", "nh_leapcomb_right", "barrett"]:
    r = [resolve_robot_model_name(n, assets_dir=A, meta=m) for A, m in ((A0, m0), (A1, m1))]
    print(n, r[0], "->", r[1]); bad += [n] if r[0] != r[1] else []
print("leaphand_right ->", resolve_robot_model_name("leaphand_right", assets_dir=A1, meta=m1))
sys.exit(f"RESOLUTION CHANGED: {bad}" if bad else 0)
PY
    ) 2>&1 | grep -v -i warn | tee $K/resolution_check.txt; rc=${PIPESTATUS[0]}; rm -rf $T; [ $rc = 0 ] || exit 5
    cp -a $SRC $S/kite/assets/dro_urdf_robot/
  fi
  ( cd $SRC && find . -type f | sort | xargs sha256sum ) > $K/assets_src.sha256
  ( cd $S/kite/assets/dro_urdf_robot/leaphand && find . -type f | sort | xargs sha256sum ) > $K/assets_copy.sha256
  cmp $K/assets_src.sha256 $K/assets_copy.sha256 || { echo "asset copy differs" >&2; exit 4; }
  B0DS=$G/getkite_runs/leap_head/cluster_kite_code/b0-ds/best.pt
  ( . $S/env.sh; export PYTHONPATH=$REPO/src GETKITE_LEAP_REGIME=kite_code GETKITE_LEAP_DATA=$G/get-ur-kite/third_party/get-ur-kite-dataset/data
    python -c "import sys; from getkite.closed_loop.kite_shadow_adapter import make_leap_descriptor as m; print(m(*sys.argv[1:]))" \
      $S/ckpt/kite_b0ds.pt $B0DS $S/kite/assets
    python -u scripts/eval_kite_head.py $B0DS --max-examples 2000 --device cpu --out $K/g1.json 2>&1 | grep -v -i warn | tail -5
    python - $K/g1.json $G/getkite_runs/leap_head/cluster_kite_code/b0-ds.g4.json <<'PY'
import json, sys
new, old = (json.load(open(p)) for p in sys.argv[1:])
d = abs(new["pred"]["contact_mm"] - old["pred"]["contact_mm"]); print("G1 |contact_mm new - G4| =", d, new["examples"], old["examples"])
sys.exit(0 if d <= 0.01 and new["examples"] == old["examples"] else "G1 FAILED")
PY
  ) ;;
kitechecks)  # F4 on shipped eps 0-4 and F3-K on shipped ep 5, nominal LEAP, row kite_b0ds
  C=$OUT/checks_kite; mkdir -p $C; export PA_ROOT=$S PA_OUT=$C BW1_JOB=leapc PA_DATA=$G/leap_data
  for e in 0 1 2 3 4 5; do echo "leapnom kite_b0ds $e"; done | xargs -P 6 -L 1 bash -c 'bash scripts/closed_loop_sim/bw1/one.sh shipped "$0" "$1" "$2"'
  ( . $S/env.sh; export PYTHONPATH=$REPO/src:$PYTHONPATH
    python scripts/closed_loop_sim/check_kite_leap_adapter.py --run $C/runs/leapnom/kite_b0ds/5 ) > $C/f3k.log 2>&1 || true
  grep -v -i warn $C/f3k.log | tail -30; for e in 0 1 2 3 4 5; do echo "ep$e $(cat $C/runs/leapnom/kite_b0ds/$e/done) $(tail -1 $C/runs/leapnom/kite_b0ds/$e/run.log)"; done
  grep -l "Cannot initialize a EGL" $C/runs/leapnom/kite_b0ds/*/kite_log.txt || true ;;
kiteruns)  # s13000000, nominal LEAP, KITE row only; only after kitechecks pass
  [ -f "$OUT/checks_kite/runs/leapnom/kite_b0ds/5/kite_leap_check.json" ] || { echo "no F3-K result" >&2; exit 3; }
  NH2_ROOT=$S NH2_OUT=$OUT NH2_DATA=$G/leap_data NH2_SET=13000000 NH2_RUN_JOB=leap13 NH2_QUEUE_TAG=kite_b0ds \
    NH2_RUN_ROWS=kite_b0ds NH2_JOBS=${NH2_JOBS:-16} GETKITE_MAIN=$G bash scripts/eval_new_models/nh2_local.sh run leapnom ;;
*) echo "unknown stage $1"; exit 2 ;;
esac
echo "end=$(date -Is)"
