#!/bin/bash
# The KITE-head baseline chain (slurm/kite_baselines.sbatch) on one machine, stage after stage, resumable.
#   bash slurm/run_kite_baselines_local.sh            start, or resume after a stop / crash / reboot
#   bash slurm/run_kite_baselines_local.sh --stop     stop it (the B0-ds/B4 epoch in progress is lost, B3: the run in progress)
#   bash slurm/run_kite_baselines_local.sh --status   finished stages, the current one, and the end of its log
# Order: check -> gen -> b0ds -> matrix -> b4 (each hand) -> b3 (each hand: 1k, 4k, 16k).
# A finished stage leaves $OUT/.done/<stage>; a rerun skips it. b0ds and b4 continue from their resume.pt (last
# finished epoch), b3 skips runs whose json exists. Logs: $OUT/logs/<stage>.log. Same recipe as the cluster.
# Defaults (override in the environment): data and runs under outputs/, the dataset data/ of the submodule, the
# laptop's b0-trunk checkpoint, and the laptop's own KITE LEAP template (GETKITE_KITE_TEMPLATE unset).
set -uo pipefail
cd "$(dirname "$0")/.."
export GETKITE_LEAP_REGIME=${GETKITE_LEAP_REGIME:-kite_code}
export GETKITE_PY=${GETKITE_PY:-$(command -v python)}
export GETKITE_LEAP_DATA=${GETKITE_LEAP_DATA:-$PWD/third_party/get-ur-kite-dataset/data}
export GETKITE_DATA=${GETKITE_DATA:-$PWD/outputs}
export GETKITE_RUNS=${GETKITE_RUNS:-$PWD/outputs}
export GETKITE_BASELINES_OUT=${GETKITE_BASELINES_OUT:-$PWD/outputs/leap_head/local_$GETKITE_LEAP_REGIME}
export GETKITE_B0DS_INIT=${GETKITE_B0DS_INIT:-$PWD/outputs/leap_head/local/b0-trunk/last.pt}
OUT=$GETKITE_BASELINES_OUT
DATA=$GETKITE_DATA/leap_head$([ "$GETKITE_LEAP_REGIME" = kite ] || echo "_$GETKITE_LEAP_REGIME")
mkdir -p "$OUT/.done" "$OUT/logs"

case ${1:-} in
--stop)
  [ -f "$OUT/runner.pid" ] && kill -TERM -- "-$(cat "$OUT/runner.pid")" 2>/dev/null && echo "stopped" || echo "not running"
  exit 0 ;;
--status)
  echo "done: $(ls "$OUT/.done" | tr '\n' ' ')"
  [ -f "$OUT/current" ] && { echo "current: $(cat "$OUT/current")"; tail -3 "$OUT/logs/$(cat "$OUT/current").log"; }
  exit 0 ;;
esac

if [ -f "$OUT/runner.pid" ] && kill -0 "$(cat "$OUT/runner.pid")" 2>/dev/null; then
  echo "already running (pid $(cat "$OUT/runner.pid"))"; exit 1
fi
# own process group, so --stop reaches the training processes too
if [ "${_KB_LEADER:-}" != 1 ]; then
  _KB_LEADER=1 exec setsid -w "$0" "$@"
fi
echo $$ > "$OUT/runner.pid"
echo "[local] $(date -Is) regime $GETKITE_LEAP_REGIME  data $GETKITE_LEAP_DATA  out $OUT"

stage() {  # stage name [array task] [cpus]
  local name=$1 task=${2:-} tag=$1${2:+_$2}
  [ -f "$OUT/.done/$tag" ] && { echo "[local] $tag done, skipped"; return 0; }
  echo "$tag" > "$OUT/current"
  echo "[local] $(date +%T) $tag"
  SLURM_ARRAY_TASK_ID=${task:-0} SLURM_CPUS_PER_TASK=${3:-8} bash slurm/kite_baselines.sbatch "$name" >> "$OUT/logs/$tag.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then echo "[local] $(date +%T) $tag FAILED (exit $rc), see $OUT/logs/$tag.log"; exit $rc; fi
  touch "$OUT/.done/$tag"
  echo "[local] $(date +%T) $tag done"
}

stage check "" 4
stage gen "" 12
stage b0ds
stage matrix
for i in $(seq 0 $(($(wc -l < "$DATA/b4_hands.txt") - 1))); do stage b4 "$i"; done
for i in $(seq 0 $(($(wc -l < "$DATA/b3_hands.txt") - 1))); do stage b3 "$i"; done
rm -f "$OUT/current"
echo "[local] $(date -Is) all stages done"
