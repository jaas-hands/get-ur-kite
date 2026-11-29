#!/bin/bash
# Run one decoder on one Objects-Placing episode in the live simulator set up by setup_sim.sh.
#
#   bash scripts/closed_loop_sim/run_episode.sh <ROOT> <episode> <out_dir> [<j1_checkpoint>|kite] [--video] [--hand barrett|wuji|allegro]
#
# Decoder: "kite" (default) = KITE's released decoder; otherwise a J1 checkpoint (CF-3e / CF-3h ...; canonical frame).
# Barrett (default, unchanged): Janice's demo_task.py and her "cf3e" adapter; writes scores_placing_barrett.json.
# --hand wuji|allegro: scripts/closed_loop_sim/demo_task_j1.py with our hand-agnostic adapter
#   (getkite.closed_loop.j1_rollout_adapter, run from this repo's src/), then contact_lag.py -> <out_dir>/lag/;
#   writes scores_placing_<hand>.json.
# Always writes the per-step trace (--trace). Headless runs need --record (without it demo_task.py opens a GLFW
# viewer); without --video the video is 320x240. One episode takes ~12-30 s on one core (OMP_NUM_THREADS=1); run
# episodes as parallel processes.
set -euo pipefail
HAND=barrett; pos=()
while [ $# -gt 0 ]; do case "$1" in --hand) HAND=${2:?--hand needs a value}; shift 2;; *) pos+=("$1"); shift;; esac; done
set -- "${pos[@]}"
ROOT=${1:?usage: run_episode.sh <ROOT> <episode> <out_dir> [ckpt|kite] [--video] [--hand H]}; EP=${2:?episode}; OUT=${3:?out_dir}
DECODER=${4:-kite}; SIZE=320x240; [ "${5:-}" = --video ] && SIZE=960x640
case "$HAND" in barrett|wuji|allegro) ;; *) echo "--hand must be barrett, wuji or allegro" >&2; exit 2;; esac
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
ROOT=$(cd "$ROOT" && pwd); mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
. "$ROOT/env.sh"
CKPT=""; [ "$DECODER" = kite ] || CKPT="$(cd "$(dirname "$DECODER")" && pwd)/$(basename "$DECODER")"
if [ "$HAND" = barrett ]; then
  cd "$ROOT/gk"
  args=(--hand barrett --indices "$EP" --record --trace --video-size "$SIZE" --out "$OUT")
  [ -z "$CKPT" ] || args+=(--decoder cf3e --decoder-checkpoint "$CKPT")
  python scripts/demo_task.py "${args[@]}" -- online_rollout.device=cpu online_rollout.backend=raw env.backend=raw \
    > "$OUT/demo_stdout.log" 2>&1
else
  export PYTHONPATH="$REPO/src:$ROOT/gkd" CLOSED_LOOP_SIM_ROOT="$ROOT"
  cd "$REPO"
  args=(--hand "$HAND" --indices "$EP" --record --trace --video-size "$SIZE" --out "$OUT")
  [ -z "$CKPT" ] || args+=(--decoder j1 --decoder-checkpoint "$CKPT")
  python scripts/closed_loop_sim/demo_task_j1.py "${args[@]}" -- online_rollout.device=cpu online_rollout.backend=raw \
    env.backend=raw > "$OUT/demo_stdout.log" 2>&1
  python scripts/closed_loop_sim/contact_lag.py --run "$OUT" > "$OUT/contact_lag.log" 2>&1
fi
python - "$OUT/scores_placing_$HAND.json" <<'EOF'
import json, sys
e = json.load(open(sys.argv[1]))["episodes"][0]
print(f"success {e['success']}  staged score {100 * e['score']:.2f}%  steps {e.get('steps')}  final {e.get('progress_final')}")
EOF
