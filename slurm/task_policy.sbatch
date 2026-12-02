#!/bin/bash
#SBATCH -J task-policy
#SBATCH -p fang
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 08:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
# KITE task (interaction) policy rollouts with KITE's decoder or ours (scripts/run_task_policy.py).
# The policy bundle is private: copy it to the cluster yourself (never into the repo) and point
# GETKITE_TASK_POLICY_BUNDLE at it; the check stage installs it into $KITE_ROOT (untracked files only).
#
#   sbatch slurm/task_policy.sbatch check                       # env + assets + bundle, then 1 KITE episode
#   sbatch --array=0-9 slurm/task_policy.sbatch run TASK HAND DECODER SEED [CHUNK]
#       one array task = CHUNK episodes (default 10) starting at TASK_ID*CHUNK; 0-9 covers all 100.
#       DECODER=cf3e needs GETKITE_CF3E_CKPT. Add --gres=gpu:1 for Barrett placing (mjlab backend);
#       all other configs use KITE's raw MuJoCo backend and run on CPU (the policy then runs on CPU too);
#       CPU nodes render with OSMesa, which must be installed in the env (the render test says so if not).
# Partition: fang by default (our priority partition); `sbatch -p <other>` overrides it.
# Outputs: $GETKITE_RUNS/task_policy/<task>/<hand>/<decoder>/seed_<n>/chunk_<start>/{results.npz,run_manifest.json}
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; source slurm/env.sh
# The policy sees rendered camera point clouds, so every episode needs an offscreen renderer: EGL on a node
# with an allocated NVIDIA GPU, else OSMesa (software, CPU). Override with MUJOCO_GL=... if needed.
if [ -z "${MUJOCO_GL:-}" ]; then
  if nvidia-smi -L >/dev/null 2>&1; then MUJOCO_GL=egl; else MUJOCO_GL=osmesa; fi
fi
export MUJOCO_GL PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-$MUJOCO_GL}
export GETKITE_KITE_ROOT=$KITE_ROOT WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
STAGE=$1; shift
echo "host=$(hostname -s) start=$(date -Is) stage=$STAGE args=$* kite=$KITE_ROOT MUJOCO_GL=$MUJOCO_GL"
# Fail in seconds (not after the policy load) if this node cannot render.
"$GETKITE_PY" -c "
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=\'.1\'/></worldbody></mujoco>')
r = mujoco.Renderer(m, 64, 64); d = mujoco.MjData(m); mujoco.mj_forward(m, d); r.update_scene(d); r.render(); r.close()
print('render ok')" || { echo "No offscreen rendering with MUJOCO_GL=$MUJOCO_GL on $(hostname -s): use a GPU node (--gres=gpu:1) or install OSMesa (conda install -c conda-forge mesalib)"; exit 3; }
# A GPU node can have a card our torch build has no kernels for (e.g. TITAN Xp, sm_61): torch.cuda.is_available()
# is still True and the run dies at the first kernel. Run one; on failure resubmit this job (same array index,
# partition, time, GPU request) with this node excluded. Excluded nodes accumulate in GETKITE_EXCLUDE.
if nvidia-smi -L >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader || true
  if ! "$GETKITE_PY" -c "import torch; print('cuda kernel ok', float(torch.ones(8, device='cuda').norm()), torch.cuda.get_device_name(0))"; then
    host=$(hostname -s)
    orig=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'ExcNodeList=[^ ]*' | cut -d= -f2 || true); [ "$orig" = "(null)" ] && orig=""
    excl=$(echo "${GETKITE_EXCLUDE:-},${orig},${host}" | tr ',' '\n' | grep -v '^$' | sort -u | paste -sd,)
    tl=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'TimeLimit=[^ ]*' | cut -d= -f2 || true)
    part=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o ' Partition=[^ ]*' | cut -d= -f2 || true)
    arr=${SLURM_ARRAY_TASK_ID:+--array=$SLURM_ARRAY_TASK_ID}
    echo "GPU on $host unusable with this torch; resubmitting with --exclude=$excl"
    GETKITE_EXCLUDE=$excl sbatch --export=ALL --exclude="$excl" --gres=gpu:1 ${tl:+-t "$tl"} ${part:+-p "$part"} $arr \
      -J "$SLURM_JOB_NAME" slurm/task_policy.sbatch "$STAGE" "$@"
    exit 0
  fi
fi
DEVICE=$("$GETKITE_PY" -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")

case $STAGE in
  check)
    : "${GETKITE_TASK_POLICY_BUNDLE:?set it to the unpacked KITE_task_policies_1361595 folder}"
    "$GETKITE_PY" -c "import mujoco, hydra, omegaconf, pytorch3d; print('mujoco', mujoco.__version__)"
    "$GETKITE_PY" -c "import mjlab" 2>/dev/null && echo "mjlab ok" || echo "mjlab MISSING (Barrett placing needs it)"
    for p in checkpoints/decoder/release.pt experiment/assets/object_suite_convex_decomposition_128 \
             experiment/data/high_level_policy/barrett_start_pose.pt assets/dro_urdf_robot/barrett; do
      [ -e "$KITE_ROOT/$p" ] && echo "ok $p" || { echo "MISSING $KITE_ROOT/$p (run KITE's download_assets.py)"; exit 1; }
    done
    "$GETKITE_PY" scripts/install_kite_task_policies.py --bundle "$GETKITE_TASK_POLICY_BUNDLE"
    "$GETKITE_PY" scripts/run_task_policy.py --task keyboard --hand barrett --seed 1 --decoder kite --count 1 \
      --device "$DEVICE" --out "$GETKITE_RUNS/task_policy/check/keyboard_barrett_kite"
    ;;
  run)
    TASK=$1 HAND=$2 DECODER=$3 SEED=$4 CHUNK=${5:-10}
    START=$(( ${SLURM_ARRAY_TASK_ID:-0} * CHUNK ))
    OUT=$GETKITE_RUNS/task_policy/$TASK/$HAND/$DECODER/seed_$SEED/chunk_$(printf %03d $START)
    if [ -f "$OUT/run_manifest.json" ] && grep -q '"status": "ok"' "$OUT/run_manifest.json"; then
      echo "done already: $OUT"; exit 0
    fi
    CK=()
    [ "$DECODER" != kite ] && CK=(--checkpoint "${GETKITE_CF3E_CKPT:?set GETKITE_CF3E_CKPT}")
    "$GETKITE_PY" scripts/run_task_policy.py --task "$TASK" --hand "$HAND" --seed "$SEED" --decoder "$DECODER" \
      "${CK[@]}" --start-index "$START" --count "$CHUNK" --device "$DEVICE" --out "$OUT"
    ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "end=$(date -Is)"
