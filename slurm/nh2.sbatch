#!/bin/bash
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o slurm/logs/%x-%j.out
# docs/nh2_live_plan.md on the cluster (CPU only). Submit from the repo root with
#   export GETKITE_PY=<getyourkite python> KITE_ROOT=<a KITE checkout at 1361595 holding checkpoints/decoder/>
#   sbatch -p default_partition -J nh2-setup  slurm/nh2.sbatch setup    # sim root + adapters + KITE patch (BUILD artifacts)
#   sbatch -p default_partition -J nh2-genset slurm/nh2.sbatch genset   # fresh set s11000000 (validator verdict + sha only)
# Sim root: $NH2_ROOT (default ../nh2_sim). Outputs and logs: $GETKITE_RUNS/nh2/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; source slurm/env.sh
# Snapshot guard (2026-12-02): jobs run from a frozen per-commit checkout; refuse if it is not the commit submitted, or if the
# shared KITE checkout moved. Submit with EXPECT_COMMIT=<short sha> from ~/GRILL/evals-snap/<sha>.
if [ -n "${EXPECT_COMMIT:-}" ] && [ "$(git rev-parse --short=7 HEAD)" != "${EXPECT_COMMIT:0:7}" ]; then
  echo "REFUSED: checkout is $(git rev-parse --short HEAD), job was submitted for $EXPECT_COMMIT" >&2; exit 9; fi
[ "$(git -C "$KITE_ROOT" rev-parse --short=7 HEAD)" = 1361595 ] || { echo "REFUSED: KITE_ROOT is not at 1361595" >&2; exit 9; }
REPO=$PWD; STAGE=$1; shift
ROOT=${NH2_ROOT:-$(cd .. && pwd)/nh2_sim}; OUT=$GETKITE_RUNS/nh2; mkdir -p "$ROOT" "$OUT"
EXT=$GETKITE_EXTERNAL
echo "host=$(hostname -s) start=$(date -Is) stage=$STAGE commit=$(git rev-parse --short HEAD) root=$ROOT"
case $STAGE in
setup)
  # Local clones first (the cluster has no https credentials for the private repos); setup_sim.sh then checks out its pins.
  MAIN=$(cd "$KITE_ROOT/../.." && pwd)
  clone() {  # <local source repo> <dir>: clone, then fetch every ref of the source (pinned commits may sit on remote branches)
    [ -d "$2/.git" ] || git clone -q "$1" "$2"
    git -C "$2" fetch -q "$1" '+refs/*:refs/remotes/src/*'
  }
  clone "$MAIN" "$ROOT/gk"; clone "$KITE_ROOT" "$ROOT/kite"; clone "$MAIN/third_party/get-ur-kite-dataset" "$ROOT/gkd"
  bash scripts/closed_loop_sim/setup_sim.sh "$ROOT" "$KITE_ROOT/checkpoints/decoder"
  # External-hand adapters (same builder as the offline guard), then NH's KITE patch with the artifacts built here
  bash scripts/decoder/external_hands/fetch_assets.sh
  "$GETKITE_PY" -u scripts/decoder/external_hands/make_hand_adapter.py --hand all --n 500
  bash scripts/closed_loop_sim/newhand/apply_kite_patch.sh "$ROOT" "$EXT" "$EXT/spider_repo/spider/assets/robots" \
    "$EXT/mujoco_menagerie" "BUILD:$OUT/kite_artifacts_built.json"
  # Compare with Aryan's side's artifacts (docs/nh2_live_plan.md: a mismatch is a stop point; reported, not fixed here)
  "$GETKITE_PY" - "$OUT/kite_artifacts_built.json" scripts/closed_loop_sim/newhand/kite_artifacts.json <<'PY'
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
for k in sorted(set(a) | set(b)):
    sa, sb = (a.get(k) or {}).get("sha256"), (b.get(k) or {}).get("sha256")
    print(f"{k:22s} {'MATCH' if sa == sb else 'DIFFERS'}  built {str(sa)[:16]}  aryan {str(sb)[:16]}")
PY
  ;;
genset)
  E=$ROOT G=$OUT/genset_s11000000 bash scripts/closed_loop_sim/fresh_set/gen_set.sh 11000000
  cat "$OUT/genset_s11000000/SHA256SUMS"; tail -3 "$OUT/genset_s11000000/validate_contacts.txt"
  ;;
genset13)  # docs/leap_live_plan.md: the final untouched set s13000000 (validator verdict + sha only)
  G=$GETKITE_RUNS/leap_live/genset_s13000000; mkdir -p "$(dirname "$G")"
  E=$ROOT G=$G bash scripts/closed_loop_sim/fresh_set/gen_set.sh 13000000
  cat "$G/SHA256SUMS"; tail -3 "$G/validate_contacts.txt"
  ;;
genset-encode)  # resume after a preemption during encoding: the remaining steps of fresh_set/gen_set.sh, same commands
  G=$OUT/genset_s11000000; H=$ROOT/kite/experiment/data/high_level_policy
  P=$H/100_franka_robotiq_object_suite_pick_place_high_level_fresh_s11000000.pt
  C=$H/object_suite_main_paper_contacts_v1_fresh_s11000000.pt
  for f in $G/collect_*.log; do grep -q '^exit=0' $f || { echo "collect not finished: $f" >&2; exit 3; }; done
  [ "$(ls $G/collect_*.log | wc -l)" = 6 ] && grep -q '100 episodes' $G/merge.log && [ -f "$P" ] || { echo "merge not finished" >&2; exit 4; }
  [ -e "$C" ] && { echo "refusing: contacts exist" >&2; exit 2; }
  . "$ROOT/env.sh"; cd "$ROOT/kite"; HERE=$REPO/scripts/closed_loop_sim/fresh_set
  PYTHONUNBUFFERED=1 python experiment/encode_contacts.py preprocess.source_pt=$P preprocess.output_path=$C hydra.run.dir=$G/hydra_encode > $G/encode.log 2>&1
  echo exit=$? >> $G/encode.log; grep -q '^exit=0' $G/encode.log || { echo encode failed; exit 5; }
  python -I $HERE/validate_contacts.py $C $P $H/object_suite_main_paper_contacts_v1_test.pt > $G/validate_contacts.txt 2>&1 || { echo validate failed; exit 6; }
  ( cd $H && sha256sum $(basename $P) $(basename $C) ) > $G/SHA256SUMS
  cd "$REPO"; echo GEN_11000000_DONE; cat $G/SHA256SUMS; tail -3 $G/validate_contacts.txt
  ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "end=$(date -Is)"
