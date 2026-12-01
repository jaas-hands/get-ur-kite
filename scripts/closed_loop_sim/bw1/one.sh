#!/bin/bash
# bw1/one.sh <set> <hand> <row> <ep>: one live-sim run for BW-1 selection / report (docs/bw1_proposal.md) and its part 2
# (docs/bw1_part2_proposal.md). 1 decoder call per control step, our J1 adapter (as probe A), no run-time scaling except
# the reference row bnew_tail_s0_wrist15 (wrist-only alpha 1.5 = probe A's A4). Idempotent (done file); never reruns.
#   <set>  4000000 | 5000000 | 6000000 (fresh episode set);  <row>  kite | <name> with checkpoint $PA_ROOT/ckpt/<name>.pt
#          | bnew_tail_s0_wrist15
# Env: PA_ROOT (closed-loop-sim root: env.sh, kite/, ckpt/), PA_OUT (output root), PA_DATA (dir with the fresh set files)
set -u
set_=$1 h=$2 row=$3 ep=$4; out=$PA_OUT/runs/$h/$row/$ep; [ -f $out/done ] && exit 0; mkdir -p $out
HERE=$(cd "$(dirname "$0")" && pwd)
C=$PA_DATA/object_suite_main_paper_contacts_v1_fresh_s$set_.pt; R=$PA_DATA/100_franka_robotiq_object_suite_pick_place_high_level_fresh_s$set_.pt
unset J1_STEP_GAIN_FORCE; extra=()
case $row in
  kite) dec=kite;;
  bnew_tail_s0_wrist15) dec=$PA_ROOT/ckpt/bnew_tail_s0.pt; extra=(--alpha-wrist 1.5 --alpha-fingers 1);;
  *) dec=$PA_ROOT/ckpt/$row.pt; [ -f "$dec" ] || { echo "no checkpoint $dec" >&2; exit 2; };;
esac
timeout 1800 bash $HERE/../run_episode.sh $PA_ROOT $ep $out $dec --hand $h --adapter ours --contacts $C --reset $R "${extra[@]}" > $out/run.log 2>&1
echo "rc=$?" > $out/done; echo "$(date +%T) $h $row $ep $(cat $out/done) $(tail -1 $out/run.log)" >> $PA_OUT/progress.log
