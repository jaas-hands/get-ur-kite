#!/bin/bash
# bw1/one.sh <set> <hand> <row> <ep>: one live-sim run for BW-1 selection / report (docs/bw1_proposal.md) and its part 2
# (docs/bw1_part2_proposal.md). 1 decoder call per control step, our J1 adapter (as probe A), no run-time scaling except
# the reference row bnew_tail_s0_wrist15 (wrist-only alpha 1.5 = probe A's A4). Idempotent (done file); never reruns.
#   <set>  4000000 | 5000000 | 7000000 | 3000000 | 8000000 (fresh episode set; see the guard)
#          | shipped (KITE's shipped placing episodes; NH stage-1 checks only);  <row>  kite | <name> with checkpoint $PA_ROOT/ckpt/<name>.pt
#          | bnew_tail_s0_wrist15
# Env: PA_ROOT (closed-loop-sim root: env.sh, kite/, ckpt/), PA_OUT (output root), PA_DATA (dir with the fresh set files),
#      BW1_JOB (selection | report | part2 | part3 | check | newhand | nhs1 | exp6; see the guard below)
set -u
set_=$1 h=$2 row=$3 ep=$4
# Episode-set guard (Aryan, 2026-12-01): BW1_JOB must name the job, and each job may use only its set:
#   selection -> s4000000 (BW-1 snapshots before the report); report -> s5000000 (final BW-1 report only);
#   part2 / part3 -> s7000000 (part-2 / part-3 readouts only; s6000000 retired by Aryan, 2026-12-01);
#   check -> s3000000 (loader / adapter checks).
#   (docs/newhand_live_proposal.md, 2026-12-01) newhand -> s8000000 with an external hand only (NH stage 2);
#   exp6 -> s8000000 with barrett / wuji / allegro only (exp-6 live gate; Aryan 2026-12-01: "stop s9000000" ~23:08 and
#   "stop s9100000 too" ~23:10: s9000000 / s9100000 are never used).
#   (docs/nh2_live_plan.md, Simon 2026-12-02) nh2 -> s11000000 with the 5 live external hands, Barrett / Wuji / Allegro
#   and Shadow (Part C, only after its stage 1).
#   (docs/leap_live_plan.md, Simon 2026-12-09) leapc -> shipped eps 0-5, leap13 -> s13000000, the 5 LEAP hands only.
#   nhs1 -> shipped episodes 0-5 with an external hand only (NH stage 1: F4 on eps 0-4, the F2/F3 recorded run on ep 5).
case "${BW1_JOB:-}:$set_" in
  selection:4000000|report:5000000|part2:7000000|part3:7000000|check:3000000) ;;
  newhand:8000000) case $h in ability|inspire|xhand|schunk|metahand|sharpa|aero) ;;
                     *) echo "REFUSED: BW1_JOB=newhand: s8000000 is for the 7 external hands only (NH stage 2b cancelled), not '$h'" >&2; exit 3;; esac;;
  nhs1:shipped) case $h:$ep in ability:[0-5]|inspire:[0-5]|xhand:[0-5]|schunk:[0-5]|metahand:[0-5]|sharpa:[0-5]|aero:[0-5]|shadow:[0-5]) ;;
                     *) echo "REFUSED: BW1_JOB=nhs1: shipped eps 0-5 with an external hand only, not '$h' ep '$ep'" >&2; exit 3;; esac;;
  leapc:shipped) case $h:$ep in leapnom:[0-5]|leapfs:[0-5]|leapjc:[0-5]|leapgeo:[0-5]|leapcomb:[0-5]) ;;
                     *) echo "REFUSED: BW1_JOB=leapc: shipped eps 0-5 with a LEAP hand of docs/leap_live_plan.md only, not '$h' ep '$ep'" >&2; exit 3;; esac;;
  leap13:13000000) case $h in leapnom|leapfs|leapjc|leapgeo|leapcomb) ;;
                     *) echo "REFUSED: BW1_JOB=leap13: s13000000 is for docs/leap_live_plan.md's LEAP hands only, not '$h'" >&2; exit 3;; esac;;
  nh2:11000000) case $h in inspire|aero|sharpa|metahand|schunk|barrett|wuji|allegro|shadow) ;;
                     *) echo "REFUSED: BW1_JOB=nh2: s11000000 is for docs/nh2_live_plan.md's hands only, not '$h'" >&2; exit 3;; esac;;
  exp6:8000000) case $h in barrett|wuji|allegro) ;;
                     *) echo "REFUSED: BW1_JOB=exp6: s8000000 is for barrett / wuji / allegro only, not '$h'" >&2; exit 3;; esac;;
  *) echo "REFUSED: BW1_JOB='${BW1_JOB:-}' may not use episode set s$set_" >&2; exit 3;;
esac
out=$PA_OUT/runs/$h/$row/$ep; [ -f $out/done ] && exit 0; mkdir -p $out
HERE=$(cd "$(dirname "$0")" && pwd)
C=$PA_DATA/object_suite_main_paper_contacts_v1_fresh_s$set_.pt; R=$PA_DATA/100_franka_robotiq_object_suite_pick_place_high_level_fresh_s$set_.pt
unset J1_STEP_GAIN_FORCE; extra=(); setargs=(--contacts $C --reset $R); [ "$set_" = shipped ] && setargs=()
case $row in
  kite) dec=kite;;
  bnew_tail_s0_wrist15) dec=$PA_ROOT/ckpt/bnew_tail_s0.pt; extra=(--alpha-wrist 1.5 --alpha-fingers 1);;
  *) dec=$PA_ROOT/ckpt/$row.pt; [ -f "$dec" ] || { echo "no checkpoint $dec" >&2; exit 2; };;
esac
timeout 1800 bash $HERE/../run_episode.sh $PA_ROOT $ep $out $dec --hand $h --adapter ours "${setargs[@]}" "${extra[@]}" > $out/run.log 2>&1
echo "rc=$?" > $out/done; echo "$(date +%T) $h $row $ep $(cat $out/done) $(tail -1 $out/run.log)" >> $PA_OUT/progress.log
