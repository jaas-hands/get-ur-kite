#!/bin/bash
# Submit the task-policy matrix (slurm/task_policy.sbatch run), 10 array tasks x 10 episodes per run.
#   GETKITE_CF3E_CKPT=<cf3e best.pt> bash slurm/submit_task_policy.sh [main|refs|all]
#     main  Barrett placing (GPU, mjlab) + Barrett keyboard (CPU), KITE and CF-3e, policy seeds 1-3
#     refs  KITE decoder only: Allegro/Wuji placing, Allegro/Robotiq+Stick keyboard (CPU), seeds 1-3
#     j1    J1 checkpoints through J1RolloutAdapter, placing only:
#           GETKITE_J1_ROWS="row=/path/best.pt ..." GETKITE_J1_HANDS="barrett wuji" (Barrett on GPU, others CPU)
# Partitions: GETKITE_PARTITION (default fang) for GPU jobs, GETKITE_CPU_PARTITION (default: same) for CPU jobs.
# CPU jobs render with OSMesa; set GETKITE_CPU_GRES=gpu:1 to run them on GPU nodes instead.
# Reruns skip chunks that already finished.
set -euo pipefail
cd "$(dirname "$0")/.."
WHAT=${1:-main}
P=${GETKITE_PARTITION:-fang}
PC=${GETKITE_CPU_PARTITION:-$P}
CPU_GRES=${GETKITE_CPU_GRES:+--gres=$GETKITE_CPU_GRES}
SEEDS=${GETKITE_POLICY_SEEDS:-1 2 3}
sub() {  # sub <partition> <gres or ''> task hand decoder seed [chunk row]
  local part=$1 gres=$2; shift 2
  local id; id=$(sbatch --parsable -p "$part" $gres --array=0-9 -J "tp-$1-$2-${6:-$3}-s$4" slurm/task_policy.sbatch run "$@")
  echo "$id  $*  (-p $part $gres)"
}
for s in $SEEDS; do
  if [ "$WHAT" = main ] || [ "$WHAT" = all ]; then
    : "${GETKITE_CF3E_CKPT:?set GETKITE_CF3E_CKPT to the CF-3e checkpoint}"
    [ -f "$GETKITE_CF3E_CKPT" ] || { echo "GETKITE_CF3E_CKPT=$GETKITE_CF3E_CKPT does not exist"; exit 1; }
    for dec in kite cf3e; do
      sub "$P" --gres=gpu:1 placing barrett "$dec" "$s"
      sub "$PC" "$CPU_GRES" keyboard barrett "$dec" "$s"
    done
  fi
  if [ "$WHAT" = j1 ]; then
    for rc in ${GETKITE_J1_ROWS:?set GETKITE_J1_ROWS="row=/path/best.pt ..."}; do
      row=${rc%%=*} ck=${rc#*=}
      [ -f "$ck" ] || { echo "$row: checkpoint $ck does not exist"; exit 1; }
      for h in ${GETKITE_J1_HANDS:-barrett wuji}; do
        if [ "$h" = barrett ]; then part=$P gres=--gres=gpu:1; else part=$PC gres=$CPU_GRES; fi
        GETKITE_DECODER_CKPT=$ck sub "$part" "$gres" placing "$h" j1 "$s" 10 "$row"
      done
    done
  fi
  if [ "$WHAT" = refs ] || [ "$WHAT" = all ]; then
    for h in allegro wuji; do sub "$PC" "$CPU_GRES" placing "$h" kite "$s"; done
    for h in allegro robotiq_stick; do sub "$PC" "$CPU_GRES" keyboard "$h" kite "$s"; done
  fi
done
