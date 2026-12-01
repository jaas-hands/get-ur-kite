#!/bin/bash
# Submits the KITE-head baseline chain (slurm/kite_baselines.sbatch) with dependencies:
#
#   [testdata] ─> check ─> gen ──┬─> b0ds ──┬─> matrix
#                                │          ├─> b3 (array, 12 hands: 3 per test split)
#                                └──────────┴─> b4 (array, 4 hands: 1 per test split)
#
# Data regime: $GETKITE_LEAP_REGIME (default kite_code, as the team's decoder). `check` stops the chain if splits.json is
# stale or a test hand lacks its 2,000 records; it also writes a SHA256 manifest of the test files to the run folder.
# The test files should be the team's copy (set GETKITE_LEAP_DATA to a data/ folder holding hands/, splits.json and
# examples/kite_code/); --gen-testdata generates them here instead (then compare the manifest with the team's files).
#
# Run from the repo root on the login node:
#   bash slurm/submit_kite_baselines.sh                 # everything
#   bash slurm/submit_kite_baselines.sh --skip-gen      # data already generated
#   bash slurm/submit_kite_baselines.sh --with-kite-1m  # also B0 on KITE's own data at KITE's 1M budget (G3)
#   bash slurm/submit_kite_baselines.sh --gen-testdata  # generate the kite_code test examples first (about 1.3M records)
#   bash slurm/submit_kite_baselines.sh --check-only    # only the data check
#   bash slurm/submit_kite_baselines.sh --b4-all        # only B4 on all 12 B3 hands (needs a finished b0ds): gen of the
#                                                       # 8 new hands' 200k examples, then a 12-task B4 array (the 4
#                                                       # hands with a test.json are skipped)
# Partition: $GETKITE_PARTITION (default fang). Before the first run, copy the laptop's starting checkpoint:
#   ssh CLUSTER mkdir -p GETKITE_RUNS/leap_head/init/b0-trunk
#   scp outputs/leap_head/local/b0-trunk-init/{last.pt,dataset_meta.pt} CLUSTER:GETKITE_RUNS/leap_head/init/b0-trunk/
set -euo pipefail
cd "$(dirname "$0")/.."
P=${GETKITE_PARTITION:-fang}
SKIP_GEN=0; KITE_1M=0; TESTDATA=0; CHECK_ONLY=0; B4_ALL=0
for a in "$@"; do
  case $a in --skip-gen) SKIP_GEN=1 ;; --with-kite-1m) KITE_1M=1 ;; --gen-testdata) TESTDATA=1 ;; --check-only) CHECK_ONLY=1 ;; --b4-all) B4_ALL=1 ;;
    *) echo "unknown option $a"; exit 2 ;; esac
done
export GETKITE_LEAP_REGIME=${GETKITE_LEAP_REGIME:-kite_code}
echo "regime $GETKITE_LEAP_REGIME   data ${GETKITE_LEAP_DATA:-default (see kite_baselines.sbatch)}"
mkdir -p slurm/logs
sub() { sbatch --parsable -p "$P" --export=ALL "$@"; }
CPU=(-c 32 --mem=64G --gres=gpu:0)

if [ $B4_ALL = 1 ]; then  # B4 on the 12 B3 hands, from the finished B0-ds of this regime
  GEN=$(sub -J kb-gen-b4 "${CPU[@]}" -t 03:00:00 slurm/kite_baselines.sbatch gen --sets b4 --b4-per-split 3)
  echo "gen-b4  $GEN"
  B4=$(sub -J kb-b4 -a 0-11 -t 06:00:00 --dependency=afterok:$GEN slurm/kite_baselines.sbatch b4)
  echo "b4      $B4 (12 tasks; the 4 finished hands exit at once)"
  echo "watch: squeue -u \$USER    logs: slurm/logs/"
  exit 0
fi

DEP_TD=""
if [ $TESTDATA = 1 ]; then
  TD=$(sub -J kb-testdata "${CPU[@]}" -t 03:00:00 slurm/kite_baselines.sbatch testdata)
  DEP_TD=":$TD"; echo "testdata $TD"
fi
CHECK=$(sub -J kb-check -c 4 --mem=16G --gres=gpu:0 -t 01:00:00 ${DEP_TD:+--dependency=afterok$DEP_TD} slurm/kite_baselines.sbatch check)
echo "check   $CHECK"
[ $CHECK_ONLY = 1 ] && exit 0
DEP_GEN=":$CHECK"
if [ $SKIP_GEN = 0 ]; then
  GEN=$(sub -J kb-gen "${CPU[@]}" -t 03:00:00 --dependency=afterok:$CHECK slurm/kite_baselines.sbatch gen)
  DEP_GEN=":$GEN"; echo "gen     $GEN"
fi
B0DS=$(sub -J kb-b0ds -t 12:00:00 --dependency=afterok$DEP_GEN slurm/kite_baselines.sbatch b0ds)
echo "b0ds    $B0DS"
MATRIX=$(sub -J kb-matrix -t 04:00:00 --dependency=afterok:$B0DS slurm/kite_baselines.sbatch matrix)
echo "matrix  $MATRIX"
B3=$(sub -J kb-b3 -a 0-11 -t 03:00:00 --mem=32G --dependency=afterok:$B0DS$DEP_GEN slurm/kite_baselines.sbatch b3)
echo "b3      $B3 (12 tasks)"
B4=$(sub -J kb-b4 -a 0-3 -t 06:00:00 --dependency=afterok:$B0DS$DEP_GEN slurm/kite_baselines.sbatch b4)
echo "b4      $B4 (4 tasks)"
if [ $KITE_1M = 1 ]; then
  K=$(sub -J b0-trunk-1m --export=ALL,GETKITE_B0_INIT=source,GETKITE_B0_UNFREEZE=trunk slurm/leap_head.sbatch b0-trunk-1m)
  echo "b0-trunk-1m $K (KITE's data, 1M examples, up to 24 h)"
fi
echo "watch: squeue -u \$USER    logs: slurm/logs/"
