#!/bin/bash
# Big-run Stage 1 chain (teacher ladder; docs/bigdata_proposal.md; scripts/decoder/primx/make_stage1.py). User-approved
# 2026-11-29 to run automatically after Stage 0 passes. Run from the repo root with nohup:
#   nohup bash slurm/s1_chain.sh > slurm/logs/s1_chain.out 2>&1 &
# 1. Waits for ${GETKITE_RUNS}/prim_x_stage0/STAGE0_GO.json (written only after the Stage-0 rules pass and the review is done).
#    If that file says "pass": false, or STAGE0_STOP.json appears, the chain exits without launching anything.
# 2. Submits the 9 teacher runs (s1_{same1600,x1600,x3200}_hf, seeds 0-2); every 5 min a seed with no DONE and no queued /
#    running job is resubmitted (at most 2 resubmits per seed; Slurm --requeue handles preemption).
# 3. All 9 DONE -> benchmarks (standard + Wuji/Shadow, 105 pool, 360 pool) and the external-hands eval, T800 + CF-3e re-scored.
# 4. Then scripts/decoder/primx/stage1_readout.py (committed before any result) writes the PICK / STOP decision. Nothing else.
set -uo pipefail
cd "$(dirname "$0")/.."; source slurm/env.sh
LOG=slurm/logs/s1_chain.log
EXCL=rocky,samitha-compute-01,sablab-gpu-12,portal-compute-04,cuvl-compute-05,kuleshov-compute-01,davis-compute-01,snavely-compute-01,snavely-compute-02,acadia,eas-shared-compute-01,nikola-compute-15,yosemite,ellis-compute-01,dean-compute-01,fang-compute-02,yu-compute-01,elor-compute-02,portal-compute-02,elor-compute-01,seo-compute-01,portal-compute-03
sub() { sbatch --parsable -p default_partition --exclude="$EXCL" "$@"; }
sx() { [ "$1" = 0 ] || echo "_s$1"; }
G=$GETKITE_RUNS/prim_x_stage0
echo "$(date -Is) chain start $(git log --oneline -1)" >> "$LOG"
until [ -f "$G/STAGE0_GO.json" ] || [ -f "$G/STAGE0_STOP.json" ]; do sleep 120; done
if [ -f "$G/STAGE0_STOP.json" ] || ! grep -q '"pass": true' "$G/STAGE0_GO.json"; then
  echo "$(date -Is) Stage 0 did not pass: no Stage 1 launched" >> "$LOG"; exit 0
fi
echo "$(date -Is) Stage 0 GO: $(tr -d '\n' < "$G/STAGE0_GO.json" | cut -c1-300)" >> "$LOG"
declare -A NSUB
ARMS="same1600 x1600 x3200"
while :; do
  nd=0
  for a in $ARMS; do for s in 0 1 2; do
    run=$GETKITE_RUNS/s1_${a}_hf$(sx $s); nm=kr-s1_${a}_hf$(sx $s)
    if [ -f "$run/DONE" ]; then nd=$((nd + 1)); continue; fi
    if ! squeue -h -u "$USER" -n "$nm" | grep -q .; then
      k=${NSUB[$a$s]:-0}
      if [ "$k" -lt 3 ]; then
        J=$(sub --constraint="ampere|ada|2080ti" -J "$nm" -t 08:00:00 --mem=64G --requeue slurm/joint.sbatch "configs/decoder/scratch/s1_${a}_hf$(sx $s).json")
        echo "$(date -Is) $([ "$k" = 0 ] && echo SUBMIT || echo "INCOMPLETE resubmit $k") $a s$s [$J]" >> "$LOG"; NSUB[$a$s]=$((k + 1))
      fi
    fi
  done; done
  [ "$nd" = 9 ] && break
  sleep 300
done
B=$(sub --constraint="ampere|ada|2080ti" -J kr-bench-stage1 -t 03:00:00 --mem=48G --requeue slurm/benchmark.sbatch configs/decoder/benchmark/transfer_v1_stage1.json)
V=$(sub --constraint="ampere|ada|2080ti" -J kr-bench-stage1105 -t 03:00:00 --mem=48G --requeue slurm/benchmark.sbatch configs/decoder/benchmark/transfer_v1_stage1_leapval105.json)
W=$(sub --gres=gpu:nvidia_rtx_a6000:1 -J kr-bench-stage1360 -t 04:00:00 --mem=64G --requeue slurm/benchmark.sbatch configs/decoder/benchmark/transfer_v1_stage1_leap360.json)
X=$(sub --constraint="ampere|ada|2080ti" -J kr-ext-stage1 -t 04:00:00 --mem=48G --requeue slurm/external_hands_eval.sbatch "\${GETKITE_RUNS}/external_hands_stage1_v1" d1bv cf3e s1same1600 s1x1600 s1x3200)
echo "$(date -Is) all 9 DONE; std=[$B] 105=[$V] 360=[$W] ext=[$X]" >> "$LOG"
sleep 120
while squeue -h -u "$USER" -n kr-bench-stage1,kr-bench-stage1105,kr-ext-stage1 | grep -q .; do sleep 300; done
PYTHONPATH=src "$GETKITE_PY" scripts/decoder/primx/stage1_readout.py >> "$LOG" 2>&1
echo "$(date -Is) READOUT done (see above); 360 pool may still be running (reported, not deciding)" >> "$LOG"
echo "$(date -Is) chain end" >> "$LOG"
