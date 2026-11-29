#!/bin/bash
# Run one decoder on one Barrett Objects-Placing episode in the live simulator set up by setup_sim.sh.
#
#   bash scripts/closed_loop_sim/run_episode.sh <ROOT> <episode> <out_dir> [<j1_checkpoint>|kite] [--video]
#
# Decoder: "kite" (default) = KITE's released decoder; otherwise a J1 checkpoint (CF-3e / CF-3h ...; canonical frame),
# loaded by Janice's "cf3e" adapter. Always writes the per-step trace (--trace) and scores_placing_barrett.json.
# Headless runs need --record (without it demo_task.py opens a GLFW viewer); without --video the video is 320x240.
# One episode takes ~12-20 s on one core (OMP_NUM_THREADS=1); run episodes as parallel processes.
set -euo pipefail
ROOT=${1:?usage: run_episode.sh <ROOT> <episode> <out_dir> [ckpt|kite] [--video]}; EP=${2:?episode}; OUT=${3:?out_dir}
DECODER=${4:-kite}; SIZE=320x240; [ "${5:-}" = --video ] && SIZE=960x640
ROOT=$(cd "$ROOT" && pwd); mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
. "$ROOT/env.sh"
cd "$ROOT/gk"
args=(--hand barrett --indices "$EP" --record --trace --video-size "$SIZE" --out "$OUT")
[ "$DECODER" = kite ] || args+=(--decoder cf3e --decoder-checkpoint "$(cd "$(dirname "$DECODER")" && pwd)/$(basename "$DECODER")")
python scripts/demo_task.py "${args[@]}" -- online_rollout.device=cpu online_rollout.backend=raw env.backend=raw \
  > "$OUT/demo_stdout.log" 2>&1
python - "$OUT/scores_placing_barrett.json" <<'EOF'
import json, sys
e = json.load(open(sys.argv[1]))["episodes"][0]
print(f"success {e['success']}  staged score {100 * e['score']:.2f}%  steps {e.get('steps')}  final {e.get('progress_final')}")
EOF
