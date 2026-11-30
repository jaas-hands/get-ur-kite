#!/bin/bash
# probe_a/one.sh <hand> <row> <ep>: one probe-A run on the s3000000 set (RUN_RECORD.md). Idempotent (done file); never reruns.
# Env: PA_ROOT (closed-loop-sim root with env.sh, kite/, ckpt/), PA_OUT (output root), PA_DATA (dir with the s3000000 files)
set -u
h=$1 row=$2 ep=$3; out=$PA_OUT/runs/$h/$row/$ep; [ -f $out/done ] && exit 0; mkdir -p $out
HERE=$(cd "$(dirname "$0")" && pwd)
C=$PA_DATA/object_suite_main_paper_contacts_v1_fresh_s3000000.pt; R=$PA_DATA/100_franka_robotiq_object_suite_pick_place_high_level_fresh_s3000000.pt
BNEW=$PA_ROOT/ckpt/bnew_tail_s0.pt; CF3E=$PA_ROOT/ckpt/cf3e_s0.pt
unset J1_STEP_GAIN_FORCE; extra=()
case $row in
  A0) dec=$BNEW; export J1_STEP_GAIN_FORCE=1;;
  A1) dec=$BNEW; extra=(--alpha-wrist 1.25 --alpha-fingers 1.25);;
  A2) dec=$BNEW; extra=(--alpha-wrist 1.5 --alpha-fingers 1.5);;
  A3) dec=$BNEW; extra=(--alpha-wrist 1 --alpha-fingers 1.5);;
  A4) dec=$BNEW; extra=(--alpha-wrist 1.5 --alpha-fingers 1);;
  kite) dec=kite;;
  cf3e) dec=$CF3E;;
  *) echo "unknown row $row" >&2; exit 2;;
esac
timeout 1800 bash $HERE/../run_episode.sh $PA_ROOT $ep $out $dec --hand $h --adapter ours --contacts $C --reset $R "${extra[@]}" > $out/run.log 2>&1
echo "rc=$?" > $out/done; echo "$(date +%T) $h $row $ep $(cat $out/done) $(tail -1 $out/run.log)" >> $PA_OUT/progress.log
