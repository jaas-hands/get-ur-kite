#!/bin/bash
# Big-run Stage 2 chain (docs/bigdata_proposal.md; scripts/decoder/primx/make_stage2.py, gate and extension rule fixed there).
# Launch only with the Stage-2 go (2026-11-29 night: Aryan's Claude may approve in the user's place after a Stage-1 PICK).
#   nohup bash slurm/s2_chain.sh PICK "ARMS_HERE" > slurm/logs/s2_chain.out 2>&1 &     # PICK x1600|x3200; ARMS_HERE e.g. "snew"
# * Submits the arms listed in ARMS_HERE on this cluster (3 seeds each; resubmit up to 2x if a seed has no DONE and no job).
#   Arms not listed run elsewhere (AWS); their run dirs must be copied into ${GETKITE_RUNS} for the gate.
# * When an arm's 3 seeds are DONE here: stage2_extend.py; if EXTEND, each seed's dir is copied to *_ext200k and resumed there to
#   200k (the 100k dir, used by the gate, is never modified).
# * When all 6 seeds of both arms have DONE (here or copied in): benchmarks (std+Wuji/Shadow, 105, 360) + external hands with
#   CF-3e and big re-scored, then stage2_gate.py for both arms.
set -uo pipefail
cd "$(dirname "$0")/.."; source slurm/env.sh
PICK=$1; HERE=$2
LOG=slurm/logs/s2_chain.log
EXCL=rocky,samitha-compute-01,sablab-gpu-12,portal-compute-04,cuvl-compute-05,kuleshov-compute-01,davis-compute-01,snavely-compute-01,snavely-compute-02,acadia,eas-shared-compute-01,nikola-compute-15,yosemite,ellis-compute-01,dean-compute-01,fang-compute-02,yu-compute-01,elor-compute-02,portal-compute-02,elor-compute-01,seo-compute-01,portal-compute-03
sub() { sbatch --parsable -p default_partition --exclude="$EXCL" "$@"; }
sx() { [ "$1" = 0 ] || echo "_s$1"; }
declare -A NSUB EXT
echo "$(date -Is) chain start PICK=$PICK HERE=[$HERE] $(git log --oneline -1)" >> "$LOG"
while :; do
  for a in $HERE; do
    nd=0
    for s in 0 1 2; do
      run=$GETKITE_RUNS/s2_${a}_${PICK}_hf$(sx $s); nm=kr-s2_${a}_${PICK}$(sx $s)
      if [ -f "$run/DONE" ]; then nd=$((nd + 1)); continue; fi
      if ! squeue -h -u "$USER" -n "$nm" | grep -q .; then
        k=${NSUB[$a$s]:-0}
        if [ "$k" -lt 3 ]; then
          J=$(sub --constraint="ampere|ada|2080ti" -J "$nm" -t 12:00:00 --mem=64G --requeue slurm/joint.sbatch "configs/decoder/scratch/s2_${a}_${PICK}_hf$(sx $s).json")
          echo "$(date -Is) $([ "$k" = 0 ] && echo SUBMIT || echo "INCOMPLETE resubmit $k") $a s$s [$J]" >> "$LOG"; NSUB[$a$s]=$((k + 1))
        fi
      fi
    done
    if [ "$nd" = 3 ] && [ -z "${EXT[$a]:-}" ]; then
      D=$(PYTHONPATH=src "$GETKITE_PY" scripts/decoder/primx/stage2_extend.py "s2_${a}_${PICK}_hf" 2>>"$LOG" | tail -1)
      echo "$(date -Is) $a extension rule: $D" >> "$LOG"; EXT[$a]=1
      if [ "$D" = EXTEND ]; then
        for s in 0 1 2; do
          src=$GETKITE_RUNS/s2_${a}_${PICK}_hf$(sx $s); dst=${src}_ext200k
          [ -e "$dst" ] || { cp -r "$src" "$dst"; rm -f "$dst/DONE"; }
          J=$(sub --constraint="ampere|ada|2080ti" -J "kr-s2ext_${a}_${PICK}$(sx $s)" -t 14:00:00 --mem=64G --requeue slurm/joint.sbatch \
              "configs/decoder/scratch/s2_${a}_${PICK}_hf$(sx $s).json" --set total_steps=200000 "out_dir=$dst")
          echo "$(date -Is) EXTEND $a s$s -> $dst [$J]" >> "$LOG"
        done
      fi
    fi
  done
  all=0
  for a in snew bnew; do for s in 0 1 2; do [ -f "$GETKITE_RUNS/s2_${a}_${PICK}_hf$(sx $s)/DONE" ] && all=$((all + 1)); done; done
  [ "$all" = 6 ] && break
  sleep 300
done
B=$(sub --constraint="ampere|ada|2080ti" -J kr-bench-stage2 -t 03:00:00 --mem=48G --requeue slurm/benchmark.sbatch configs/decoder/benchmark/transfer_v1_stage2_${PICK}.json)
V=$(sub --constraint="ampere|ada|2080ti" -J kr-bench-stage2105 -t 03:00:00 --mem=48G --requeue slurm/benchmark.sbatch configs/decoder/benchmark/transfer_v1_stage2_${PICK}_leapval105.json)
W=$(sub --gres=gpu:nvidia_rtx_a6000:1 -J kr-bench-stage2360 -t 04:00:00 --mem=64G --requeue slurm/benchmark.sbatch configs/decoder/benchmark/transfer_v1_stage2_${PICK}_leap360.json)
X=$(sub --constraint="ampere|ada|2080ti" -J kr-ext-stage2 -t 04:00:00 --mem=48G --requeue slurm/external_hands_eval.sbatch "\${GETKITE_RUNS}/external_hands_stage2_${PICK}_v1" cf3e cf3fbig s2snew${PICK} s2bnew${PICK})
echo "$(date -Is) all 6 DONE; std=[$B] 105=[$V] 360=[$W] ext=[$X]" >> "$LOG"
sleep 120
while squeue -h -u "$USER" -n kr-bench-stage2,kr-bench-stage2105,kr-ext-stage2 | grep -q .; do sleep 300; done
for a in snew bnew; do PYTHONPATH=src "$GETKITE_PY" scripts/decoder/primx/stage2_gate.py "$PICK" "$a" >> "$LOG" 2>&1; done
echo "$(date -Is) GATE done (see above); chain end" >> "$LOG"
