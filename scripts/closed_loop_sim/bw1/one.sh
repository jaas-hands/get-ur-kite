#!/bin/bash
# bw1/one.sh <set> <hand> <row> <ep>: one live-sim run for BW-1 selection / report (docs/bw1_proposal.md) and its part 2
# (docs/bw1_part2_proposal.md). 1 decoder call per control step, our J1 adapter (as probe A), no run-time scaling except
# the reference row bnew_tail_s0_wrist15 (wrist-only alpha 1.5 = probe A's A4). Idempotent (done file); never reruns.
#   <set>  4000000 | 5000000 | 7000000 | 3000000 | 8000000 | 9100000 (fresh episode set; see the guard)
#          | shipped (KITE's shipped placing episodes; NH stage-1 checks only);  <row>  kite | <name> with checkpoint $PA_ROOT/ckpt/<name>.pt
#          | bnew_tail_s0_wrist15
# Env: PA_ROOT (closed-loop-sim root: env.sh, kite/, ckpt/), PA_OUT (output root), PA_DATA (dir with the fresh set files),
#      BW1_JOB (selection | report | part2 | part3 | check | newhand | nhs1 | exp6 | fs | probe_b; see the guard below)
set -u
set_=$1 h=$2 row=$3 ep=$4
# Episode-set guard (Aryan, 2026-12-01): BW1_JOB must name the job, and each job may use only its set:
#   selection -> s4000000 (BW-1 snapshots before the report); report -> s5000000 (final BW-1 report only);
#   part2 / part3 -> s7000000 (part-2 / part-3 readouts only; s6000000 retired by Aryan, 2026-12-01);
#   check -> s3000000 (loader / adapter checks).
#   (docs/newhand_live_proposal.md, 2026-12-01) newhand -> s8000000 with an external hand only (NH stage 2);
#   exp6 -> s8000000 with barrett / wuji / allegro, and s9100000 with wuji only (exp-6 live gate; Aryan 2026-12-01: "stop
#   s9000000" ~23:08, so s9000000 is never used; s9100000 stopped ~23:10, then "yes generate it" ~23:50 for Wuji's second 100).
#   nhs1 -> shipped episodes 0-5 with an external hand only (NH stage 1: F4 on eps 0-4, the F2/F3 recorded run on ep 5).
#   (bw1-train docs/fs_finger_starts_proposal.md) fs -> s12000000 / s12100000 REPLACED (~04:13 live readout change): fs ->
#   s8000000 with barrett / wuji / allegro + inspire / aero / sharpa / metahand / schunk, s9100000 with wuji only.
#   (FS v2 live readout, amendment 2026-12-02 ~04:00; rows narrowed ~07:45 to the new runs only, see the fs row block below.)
#   (Aryan, 2026-12-01 ~22:22 / ~22:42) newhand and nhs1 also took the 3 recorded stage-2b LEAP bodies; REMOVED (Aryan,
#   2026-12-02 ~03:44, "remove that from the plan": NH stage 2b cancelled): newhand / nhs1 are the 7 external hands only and
#   refuse every LEAP body name.
#   (docs/press_probe_proposal.md, Aryan 2026-12-02) probe_b -> s3000000 with wuji / barrett and ONLY the 6 press rows
#   <m>_p000 / _p002 / _p004 for m = bnew_tail_s0, bw1_s2_100k_raw (checkpoint <m>, --press-frac 0 / 0.02 / 0.04); the press
#   rows exist for probe_b only. check -> s3000000 is unchanged (and cannot use the press rows).
#   CANCELLED (Aryan, 2026-12-02 ~03:51): probe_b refuses everything; the press rows stay refused for every other job.
case "${BW1_JOB:-}:$set_" in
  selection:4000000|report:5000000|part2:7000000|part3:7000000|check:3000000) ;;
  probe_b:*) echo "REFUSED: BW1_JOB=probe_b: probe B was cancelled (Aryan, 2026-12-02 ~03:51)" >&2; exit 3;;
  newhand:8000000) case $h in ability|inspire|xhand|schunk|metahand|sharpa|aero) ;;
                     *) echo "REFUSED: BW1_JOB=newhand: s8000000 is for the 7 external hands only (NH stage 2b cancelled), not '$h'" >&2; exit 3;; esac;;
  nhs1:shipped) case $h:$ep in ability:[0-5]|inspire:[0-5]|xhand:[0-5]|schunk:[0-5]|metahand:[0-5]|sharpa:[0-5]|aero:[0-5]) ;;
                     *) echo "REFUSED: BW1_JOB=nhs1: shipped eps 0-5 with an external hand only, not '$h' ep '$ep'" >&2; exit 3;; esac;;
  exp6:8000000) case $h in barrett|wuji|allegro) ;;
                     *) echo "REFUSED: BW1_JOB=exp6: s8000000 is for barrett / wuji / allegro only, not '$h'" >&2; exit 3;; esac;;
  exp6:9100000) case $h in wuji) ;;
                     *) echo "REFUSED: BW1_JOB=exp6: s9100000 is for wuji only, not '$h'" >&2; exit 3;; esac;;
  fs:8000000) case $h in barrett|wuji|allegro|inspire|aero|sharpa|metahand|schunk) ;;
                     *) echo "REFUSED: BW1_JOB=fs: s8000000 is for barrett / wuji / allegro + the 5 NH stage-2 hands only, not '$h'" >&2; exit 3;; esac;;
  fs:9100000) case $h in wuji) ;;
                     *) echo "REFUSED: BW1_JOB=fs: s9100000 is for wuji only, not '$h'" >&2; exit 3;; esac;;
  *) echo "REFUSED: BW1_JOB='${BW1_JOB:-}' may not use episode set s$set_" >&2; exit 3;;
esac
# (FS v2 live readout on s8000000 / s9100000, bw1-train fs_finger_starts_proposal.md ~04:13 + amendment ~07:45) fs runs ONLY
# the rows that do not exist yet; every other readout row is reused from exp-6 / NH stage 2 / the exp-6 addendum:
#   fs2_s0-s2_100k_raw and bw1_s0 / s1_100k_raw on all 8 hands; bw1_s2_100k_raw, cf3e_s0 and bnew_tail_s0_wrist15 on
#   barrett / wuji / allegro only (NH stage 2 has them on the 5 NH hands). Anything else is refused under fs.
if [ "${BW1_JOB:-}" = fs ]; then case $row in
  fs2_s[012]_100k_raw|bw1_s[01]_100k_raw) ;;
  bw1_s2_100k_raw|cf3e_s0|bnew_tail_s0_wrist15) case $h in barrett|wuji|allegro) ;;
      *) echo "REFUSED: BW1_JOB=fs: row '$row' on '$h' is reused from NH stage 2, not rerun" >&2; exit 3;; esac;;
  *) echo "REFUSED: BW1_JOB=fs: row '$row' is not an FS v2 new-run row (reused rows are not rerun)" >&2; exit 3;; esac; fi
# (exp-6 new-hand addendum, amendment 2026-12-02 ~05:45) newhand may run the 6 exp-6 finals e6_open_s0-s2 / e6_ctl_s0-s2 on
# inspire / aero / sharpa / metahand / schunk only (the NH stage-2 hands); any other e6_* row is refused under newhand.
if [ "${BW1_JOB:-}" = newhand ]; then case $row in
  e6_open_s[012]|e6_ctl_s[012]) case $h in inspire|aero|sharpa|metahand|schunk) ;;
      *) echo "REFUSED: BW1_JOB=newhand: exp-6 row '$row' is for inspire / aero / sharpa / metahand / schunk only, not '$h'" >&2; exit 3;; esac;;
  e6_*) echo "REFUSED: BW1_JOB=newhand: row '$row' is not an exp-6 addendum row" >&2; exit 3;;
esac; fi
out=$PA_OUT/runs/$h/$row/$ep; [ -f $out/done ] && exit 0; mkdir -p $out
HERE=$(cd "$(dirname "$0")" && pwd)
C=$PA_DATA/object_suite_main_paper_contacts_v1_fresh_s$set_.pt; R=$PA_DATA/100_franka_robotiq_object_suite_pick_place_high_level_fresh_s$set_.pt
unset J1_STEP_GAIN_FORCE; extra=(); setargs=(--contacts $C --reset $R); [ "$set_" = shipped ] && setargs=()
case $row in
  *_p000|*_p002|*_p004) [ "${BW1_JOB:-}" = probe_b ] || { echo "REFUSED: press row '$row' is for BW1_JOB=probe_b only" >&2; exit 3; }
    dec=$PA_ROOT/ckpt/${row%_p00?}.pt; [ -f "$dec" ] || { echo "no checkpoint $dec" >&2; exit 2; }
    p=${row##*_p}; extra=(--press-frac "0.${p:1:2}");;
  kite) dec=kite;;
  bnew_tail_s0_wrist15) dec=$PA_ROOT/ckpt/bnew_tail_s0.pt; extra=(--alpha-wrist 1.5 --alpha-fingers 1);;
  *) dec=$PA_ROOT/ckpt/$row.pt; [ -f "$dec" ] || { echo "no checkpoint $dec" >&2; exit 2; };;
esac
timeout 1800 bash $HERE/../run_episode.sh $PA_ROOT $ep $out $dec --hand $h --adapter ours "${setargs[@]}" "${extra[@]}" > $out/run.log 2>&1
echo "rc=$?" > $out/done; echo "$(date +%T) $h $row $ep $(cat $out/done) $(tail -1 $out/run.log)" >> $PA_OUT/progress.log
