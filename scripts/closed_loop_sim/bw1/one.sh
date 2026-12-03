#!/bin/bash
# bw1/one.sh <set> <hand> <row> <ep>: one live-sim run for BW-1 selection / report (docs/bw1_proposal.md) and its part 2
# (docs/bw1_part2_proposal.md). 1 decoder call per control step, our J1 adapter (as probe A), no run-time scaling except
# the reference row bnew_tail_s0_wrist15 (wrist-only alpha 1.5 = probe A's A4). Idempotent (done file); never reruns.
#   <set>  4000000 | 5000000 | 7000000 | 3000000 (fresh episode set; see the guard);  <row>  kite | <name> with checkpoint $PA_ROOT/ckpt/<name>.pt
#          | bnew_tail_s0_wrist15
# Env: PA_ROOT (closed-loop-sim root: env.sh, kite/, ckpt/), PA_OUT (output root), PA_DATA (dir with the fresh set files),
#      BW1_JOB (selection | report | part2 | part3 | check | d1bv; see the guard below)
set -u
set_=$1 h=$2 row=$3 ep=$4
# Episode-set guard (Aryan, 2026-12-01): BW1_JOB must name the job, and each job may use only its set:
#   selection -> s4000000 (BW-1 snapshots before the report); report -> s5000000 (final BW-1 report only);
#   part2 / part3 -> s7000000 (part-2 / part-3 readouts only; s6000000 retired by Aryan, 2026-12-01);
#   check -> s3000000 (loader / adapter checks).
#   (D1-bv live check, Aryan 2026-12-03, bw1-train docs/bw1_part2_proposal.md amendment) d1bv -> s7000000 with barrett /
#   wuji / allegro and ONLY the rows d1bv_s0 / d1bv_s1 / d1bv_s2 (d1_bv_long_hf{,_s1,_s2} best.pt); the d1bv_* rows exist for
#   d1bv only. Reference rows (kite, bnew_tail_s0, bw1_s2 / s3_100k_raw) are reused from part 2, never rerun under d1bv.
case "${BW1_JOB:-}:$set_" in
  selection:4000000|report:5000000|part2:7000000|part3:7000000|check:3000000) ;;
  d1bv:7000000) case $h in barrett|wuji|allegro) ;;
                  *) echo "REFUSED: BW1_JOB=d1bv: s7000000 is for barrett / wuji / allegro only, not '$h'" >&2; exit 3;; esac;;
  *) echo "REFUSED: BW1_JOB='${BW1_JOB:-}' may not use episode set s$set_" >&2; exit 3;;
esac
case $row in
  d1bv_s[012]) [ "${BW1_JOB:-}" = d1bv ] || { echo "REFUSED: row '$row' is for BW1_JOB=d1bv only" >&2; exit 3; };;
  *) [ "${BW1_JOB:-}" = d1bv ] && { echo "REFUSED: BW1_JOB=d1bv runs only d1bv_s0 / d1bv_s1 / d1bv_s2, not '$row'" >&2; exit 3; };;
esac
out=$PA_OUT/runs/$h/$row/$ep; [ -f $out/done ] && exit 0; mkdir -p $out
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
