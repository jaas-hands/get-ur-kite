#!/bin/bash
# Run one decoder on one Objects-Placing episode in the live simulator set up by setup_sim.sh.
#
#   bash scripts/closed_loop_sim/run_episode.sh <ROOT> <episode> <out_dir> [<j1_checkpoint>|kite] [--video] [--hand barrett|wuji|allegro]
#        [--calls 1|2|3] [--adapter janice|ours] [--contacts PT --reset PT] [--alpha-wrist A] [--alpha-fingers B] [--press-frac P]
#
# Decoder: "kite" (default) = KITE's released decoder; otherwise a J1 checkpoint (CF-3e / CF-3h ...; canonical frame).
# Barrett (default, unchanged): Janice's demo_task.py and her "cf3e" adapter; writes scores_placing_barrett.json.
# --hand wuji|allegro: scripts/closed_loop_sim/demo_task_j1.py with our hand-agnostic adapter
#   (getkite.closed_loop.j1_rollout_adapter, run from this repo's src/), then contact_lag.py -> <out_dir>/lag/;
#   writes scores_placing_<hand>.json.
# --calls N (J1 only; default 1): decoder calls per control step, Janice's refinement semantics (1baedf7); implies
#   --adapter ours on Barrett. --adapter ours: run Barrett through our adapter as well (default janice for Barrett).
# --contacts/--reset: another placing episode set (e.g. the fresh s2000000 set; fresh_set/README.md), passed to KITE as
#   online_rollout.contact_source_pt / online_rollout.object_reset_source_pt.
# --alpha-wrist / --alpha-fingers (J1 only; default 1): StepGain wrapper (j1_rollout_adapter.py); implies --adapter ours.
# --press-frac P (J1 only; not given = unchanged): post-contact finger press (probe B, docs/press_probe_proposal.md; Press in
#   j1_rollout_adapter.py); implies --adapter ours. P = 0 is off (only j1_adapter.json records press_frac 0).
# Always writes the per-step trace (--trace). Headless runs need --record (without it demo_task.py opens a GLFW
# viewer); without --video the video is 320x240. One episode takes ~12-30 s on one core (OMP_NUM_THREADS=1); run
# episodes as parallel processes.
set -euo pipefail
HAND=barrett; CALLS=1; ADAPTER=""; CONTACTS=""; RESET=""; AW=1; AF=1; PRESS=""; pos=()
while [ $# -gt 0 ]; do case "$1" in
  --hand) HAND=${2:?--hand needs a value}; shift 2;;
  --calls) CALLS=${2:?--calls needs a value}; shift 2;;
  --adapter) ADAPTER=${2:?--adapter needs a value}; shift 2;;
  --contacts) CONTACTS=${2:?--contacts needs a path}; shift 2;;
  --reset) RESET=${2:?--reset needs a path}; shift 2;;
  --alpha-wrist) AW=${2:?--alpha-wrist needs a value}; shift 2;;
  --alpha-fingers) AF=${2:?--alpha-fingers needs a value}; shift 2;;
  --press-frac) PRESS=${2:?--press-frac needs a value}; shift 2;;
  *) pos+=("$1"); shift;; esac; done
set -- "${pos[@]}"
ROOT=${1:?usage: run_episode.sh <ROOT> <episode> <out_dir> [ckpt|kite] [--video] [--hand H]}; EP=${2:?episode}; OUT=${3:?out_dir}
DECODER=${4:-kite}; SIZE=320x240; [ "${5:-}" = --video ] && SIZE=960x640
# NH (docs/newhand_live_proposal.md): the 7 external hands, registered in the sim root's KITE by newhand/apply_kite_patch.sh;
# run as KITE config object_suite_nh_<h> through our adapter only (KITE's released decoder has no head for them)
NH=0; case "$HAND" in barrett|wuji|allegro) ;; ability|inspire|xhand|schunk|metahand|sharpa|aero|leap_i0m2r0t4g3|leap_i4m2r4t4g2|leap_i0m4r3t2g4) NH=1;;
  *) echo "--hand must be barrett, wuji, allegro or an NH hand (ability inspire xhand schunk metahand sharpa aero; 2b: leap_i0m2r0t4g3 leap_i4m2r4t4g2 leap_i0m4r3t2g4)" >&2; exit 2;; esac
[ "$NH" = 0 ] || [ "$DECODER" != kite ] || { echo "KITE's released decoder has no head for NH hand $HAND (per-manipulator heads)" >&2; exit 2; }
[ "$NH" = 0 ] || [ -z "$ADAPTER" ] || [ "$ADAPTER" = ours ] || { echo "NH hands use our adapter" >&2; exit 2; }
DEMOHAND=$HAND; [ "$NH" = 0 ] || DEMOHAND=nh_$HAND
case "$CALLS" in 1|2|3) ;; *) echo "--calls must be 1, 2 or 3" >&2; exit 2;; esac
[ "$CALLS" = 1 ] || [ "$DECODER" != kite ] || { echo "--calls needs a J1 checkpoint" >&2; exit 2; }
GAIN=0; [ "$AW" = 1 ] && [ "$AF" = 1 ] || GAIN=1
[ "$GAIN" = 0 ] || [ "$DECODER" != kite ] || { echo "--alpha-* needs a J1 checkpoint" >&2; exit 2; }
[ "$GAIN" = 0 ] || [ -n "$ADAPTER" ] || ADAPTER=ours
[ -z "$PRESS" ] || [ "$DECODER" != kite ] || { echo "--press-frac needs a J1 checkpoint" >&2; exit 2; }
[ -z "$PRESS" ] || [ -n "$ADAPTER" ] || ADAPTER=ours
[ -z "$PRESS" ] || [ "$ADAPTER" = ours ] || { echo "--press-frac uses our adapter" >&2; exit 2; }
[ -n "$ADAPTER" ] || { ADAPTER=janice; [ "$HAND" != barrett ] || [ "$CALLS" = 1 ] || ADAPTER=ours; [ "$HAND" = barrett ] || ADAPTER=ours; }
[ "$HAND" = barrett ] || [ "$ADAPTER" = ours ] || { echo "--adapter janice is Barrett only" >&2; exit 2; }
[ "$CALLS" = 1 ] || [ "$ADAPTER" = ours ] || { echo "--calls > 1 uses our adapter" >&2; exit 2; }
[ "$GAIN" = 0 ] || [ "$ADAPTER" = ours ] || { echo "--alpha-* uses our adapter" >&2; exit 2; }
[ -z "$CONTACTS$RESET" ] || [ -n "$CONTACTS" -a -n "$RESET" ] || { echo "--contacts and --reset go together" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
ROOT=$(cd "$ROOT" && pwd); mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
. "$ROOT/env.sh"
SET=(); [ -z "$CONTACTS" ] || SET=("online_rollout.contact_source_pt=$(cd "$(dirname "$CONTACTS")" && pwd)/$(basename "$CONTACTS")"
  "online_rollout.object_reset_source_pt=$(cd "$(dirname "$RESET")" && pwd)/$(basename "$RESET")")
CKPT=""; [ "$DECODER" = kite ] || CKPT="$(cd "$(dirname "$DECODER")" && pwd)/$(basename "$DECODER")"
if [ "$ADAPTER" = janice ]; then
  cd "$ROOT/gk"
  args=(--hand barrett --indices "$EP" --record --trace --video-size "$SIZE" --out "$OUT")
  [ -z "$CKPT" ] || args+=(--decoder cf3e --decoder-checkpoint "$CKPT")
  python scripts/demo_task.py "${args[@]}" -- online_rollout.device=cpu online_rollout.backend=raw env.backend=raw "${SET[@]}" \
    > "$OUT/demo_stdout.log" 2>&1
else
  export PYTHONPATH="$REPO/src:$ROOT/gkd" CLOSED_LOOP_SIM_ROOT="$ROOT"
  cd "$REPO"
  args=(--hand "$DEMOHAND" --indices "$EP" --record --trace --video-size "$SIZE" --out "$OUT")
  [ -z "$CKPT" ] || args+=(--decoder j1 --decoder-checkpoint "$CKPT" --calls "$CALLS" --alpha-wrist "$AW" --alpha-fingers "$AF")
  [ -z "$PRESS" ] || args+=(--press-frac "$PRESS")
  python scripts/closed_loop_sim/demo_task_j1.py "${args[@]}" -- online_rollout.device=cpu online_rollout.backend=raw \
    env.backend=raw "${SET[@]}" > "$OUT/demo_stdout.log" 2>&1
  python scripts/closed_loop_sim/contact_lag.py --run "$OUT" > "$OUT/contact_lag.log" 2>&1
fi
python - "$OUT/scores_placing_$DEMOHAND.json" <<'EOF'
import json, sys
e = json.load(open(sys.argv[1]))["episodes"][0]
print(f"success {e['success']}  staged score {100 * e['score']:.2f}%  steps {e.get('steps')}  final {e.get('progress_final')}")
EOF
