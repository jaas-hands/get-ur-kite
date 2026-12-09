#!/bin/bash
#SBATCH -J task-policy
#SBATCH -p fang
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 08:00:00
#SBATCH --requeue
#SBATCH -o slurm/logs/%x-%A_%a.out
# KITE task (interaction) policy rollouts with KITE's decoder or ours (scripts/run_task_policy.py).
# The policy bundle is private: copy it to the cluster yourself (never into the repo) and point
# GETKITE_TASK_POLICY_BUNDLE at it; the check stage installs it into $KITE_ROOT (untracked files only).
#
#   sbatch [--gres=gpu:1] slurm/task_policy.sbatch check        # env + assets + bundle, then 1 episode per decoder
#       (GPU job: Barrett placing on mjlab; CPU job: Barrett keyboard; CF-3e too if GETKITE_CF3E_CKPT is set)
#   sbatch --array=0-9 slurm/task_policy.sbatch run TASK HAND DECODER SEED [CHUNK] [ROW]
#       one array task = CHUNK episodes (default 10) starting at TASK_ID*CHUNK; 0-9 covers all 100.
#       DECODER=cf3e|j1 needs a checkpoint: GETKITE_DECODER_CKPT (or GETKITE_CF3E_CKPT). ROW names the output
#       folder (default DECODER), e.g. ROW=bnew_tail_s0 for DECODER=j1 with that checkpoint. Add --gres=gpu:1 for Barrett placing (mjlab backend);
#       all other configs use KITE's raw MuJoCo backend and run on CPU (the policy then runs on CPU too);
#       CPU nodes render with OSMesa, which must be installed in the env (the render test says so if not).
# Partition: fang by default (our priority partition); `sbatch -p <other>` overrides it.
# Outputs: $GETKITE_RUNS/task_policy/<task>/<hand>/<row>/seed_<n>/chunk_<start>_n<CHUNK>/{results.npz,run_manifest.json}
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; source slurm/env.sh
export GETKITE_KITE_ROOT=$KITE_ROOT WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Did Slurm give this job a GPU? (nvidia-smi alone is not enough: on e.g. DGX nodes it works without one.)
if [ -n "${SLURM_JOB_ID:-}" ]; then
  GPU_ALLOC=$([ -n "${SLURM_JOB_GPUS:-}${SLURM_STEP_GPUS:-}${SLURM_GPUS_ON_NODE:-}" ] && echo 1 || echo 0)
  # Without an allocation, keep torch (and KITE, which picks cuda when it sees one) off the node's GPUs.
  [ "$GPU_ALLOC" = 0 ] && export CUDA_VISIBLE_DEVICES=""
else
  GPU_ALLOC=$(nvidia-smi -L >/dev/null 2>&1 && echo 1 || echo 0)
fi
# conda-forge's mesalib puts libOSMesa in the env's lib/, which ctypes only finds via LD_LIBRARY_PATH.
ENV_LIB=$("$GETKITE_PY" -c "import sys; print(sys.prefix)")/lib
export LD_LIBRARY_PATH=$ENV_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
STAGE=$1; shift
# Resubmit this job (same array index, partition, time, GPU request) excluding this node; at most 5 times.
resubmit_excluding_node() {
  local why=$1 host orig excl tl part arr gres n=${GETKITE_RESUBMITS:-0}; shift
  host=$(hostname -s)
  if [ -z "${SLURM_JOB_ID:-}" ] || [ "$n" -ge 5 ]; then echo "$why on $host; not resubmitting (resubmits=$n)"; exit 3; fi
  orig=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -o 'ExcNodeList=[^ ]*' | cut -d= -f2 || true); [ "$orig" = "(null)" ] && orig=""
  # ExcNodeList is compressed (e.g. snavely-compute-[04,07]); expand it before joining with commas
  [ -n "$orig" ] && orig=$(scontrol show hostnames "$orig" 2>/dev/null | paste -sd, || true)
  excl=$(echo "${GETKITE_EXCLUDE:-},${orig},${host}" | tr ',' '\n' | grep -v '^$' | sort -u | paste -sd,)
  tl=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -o 'TimeLimit=[^ ]*' | head -1 | cut -d= -f2 || true)
  part=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -o ' Partition=[^ ]*' | head -1 | cut -d= -f2 || true)
  arr=${SLURM_ARRAY_TASK_ID:+--array=$SLURM_ARRAY_TASK_ID}
  gres=""; [ "$GPU_ALLOC" = 1 ] && gres=--gres=${GETKITE_GPU_GRES:-gpu:1}
  echo "$why on $host; resubmitting with --exclude=$excl (resubmit $((n+1))/5)"
  GETKITE_RESUBMITS=$((n+1)) GETKITE_EXCLUDE=$excl sbatch --export=ALL --exclude="$excl" $gres ${tl:+-t "$tl"} ${part:+-p "$part"} $arr \
    -J "$SLURM_JOB_NAME" slurm/task_policy.sbatch "$STAGE" "$@"
  exit 0
}
echo "host=$(hostname -s) start=$(date -Is) stage=$STAGE args=$* kite=$KITE_ROOT"
# The policy sees rendered camera point clouds, so every episode needs an offscreen renderer: EGL with an
# allocated GPU, else OSMesa (software). Try them in order (or only $MUJOCO_GL if set); fail in seconds, not
# after the ~4 min policy load.
render_ok() {
  MUJOCO_GL=$1 PYOPENGL_PLATFORM=$1 "$GETKITE_PY" -c "
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=\'.1\'/></worldbody></mujoco>')
r = mujoco.Renderer(m, 64, 64); d = mujoco.MjData(m); mujoco.mj_forward(m, d); r.update_scene(d); r.render(); r.close()" 2>/dev/null
}
if [ -n "${MUJOCO_GL:-}" ]; then CANDIDATES=$MUJOCO_GL
elif [ "$GPU_ALLOC" = 1 ]; then CANDIDATES="egl osmesa"
else CANDIDATES="osmesa"; fi
GL=""
for c in $CANDIDATES; do render_ok "$c" && { GL=$c; break; }; echo "render test failed with MUJOCO_GL=$c"; done
if [ -z "$GL" ]; then
  # A missing OSMesa fails everywhere; an old CPU ("Illegal instruction", e.g. snavely-compute-07/12) only here.
  if [ "$GPU_ALLOC" = 0 ] && ! { compgen -G "$ENV_LIB/libOSMesa.so*" || compgen -G "/usr/lib/x86_64-linux-gnu/libOSMesa.so*" || compgen -G "/usr/lib64/libOSMesa.so*"; } >/dev/null; then
    echo "No OSMesa library: conda install -n getyourkite -c conda-forge mesalib (or submit with --gres=gpu:1)"; exit 3
  fi
  resubmit_excluding_node "No offscreen rendering (tried: $CANDIDATES)" "$@"
fi
export MUJOCO_GL=$GL PYOPENGL_PLATFORM=$GL
echo "render ok: MUJOCO_GL=$GL gpu_allocated=$GPU_ALLOC"
# A GPU node can have a card our torch build has no kernels for (e.g. TITAN Xp, sm_61): torch.cuda.is_available()
# is still True and the run dies at the first kernel. Run one; on failure resubmit this job (same array index,
# partition, time, GPU request) with this node excluded. Excluded nodes accumulate in GETKITE_EXCLUDE.
if [ "$GPU_ALLOC" = 1 ]; then
  nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader || true
  if ! "$GETKITE_PY" -c "import torch; print('cuda kernel ok', float(torch.ones(8, device='cuda').norm()), torch.cuda.get_device_name(0))"; then
    resubmit_excluding_node "GPU unusable with this torch" "$@"
  fi
fi
DEVICE=cpu
[ "$GPU_ALLOC" = 1 ] && DEVICE=cuda

case $STAGE in
  check)
    : "${GETKITE_TASK_POLICY_BUNDLE:?set it to the unpacked KITE_task_policies_1361595 folder}"
    "$GETKITE_PY" -c "import mujoco, hydra, omegaconf, pytorch3d; print('mujoco', mujoco.__version__)"
    "$GETKITE_PY" -c "import mjlab" 2>/dev/null && echo "mjlab ok" || echo "mjlab MISSING (Barrett placing needs it)"
    for p in checkpoints/decoder/release.pt experiment/assets/object_suite_convex_decomposition_128 \
             experiment/data/high_level_policy/barrett_start_pose.pt \
             experiment/data/high_level_policy/100_franka_robotiq_object_suite_pick_place_high_level_test_v2.pt \
             assets/dro_urdf_robot/barrett; do
      [ -e "$KITE_ROOT/$p" ] && echo "ok $p" || { echo "MISSING $KITE_ROOT/$p (run KITE's download_assets.py)"; exit 1; }
    done
    "$GETKITE_PY" scripts/install_kite_task_policies.py --bundle "$GETKITE_TASK_POLICY_BUNDLE"
    # One episode per decoder: Barrett placing (mjlab) on a GPU job, Barrett keyboard (raw MuJoCo) on a CPU job.
    # Episode 0 of each matches the authors' one-episode validation in TASK_POLICY_MANIFEST.json.
    if [ "$GPU_ALLOC" = 1 ]; then CT=placing; else CT=keyboard; fi
    DECS="kite"; [ -n "${GETKITE_CF3E_CKPT:-}" ] && DECS="kite cf3e" || echo "GETKITE_CF3E_CKPT unset: checking KITE's decoder only"
    [ -z "${GETKITE_CF3E_CKPT:-}" ] || [ -f "$GETKITE_CF3E_CKPT" ] || { echo "GETKITE_CF3E_CKPT=$GETKITE_CF3E_CKPT does not exist"; exit 1; }
    echo "GETKITE_CF3E_CKPT=${GETKITE_CF3E_CKPT:-<unset>}"
    RC=0
    for dec in $DECS; do  # run every decoder even if one fails; the job fails at the end if any did
      CK=(); [ "$dec" != kite ] && CK=(--checkpoint "$GETKITE_CF3E_CKPT")
      echo "=== check: $CT barrett decoder=$dec device=$DEVICE"
      "$GETKITE_PY" scripts/run_task_policy.py --task $CT --hand barrett --seed 1 --decoder $dec "${CK[@]}" --count 1 \
        --device "$DEVICE" --out "$GETKITE_RUNS/task_policy/check/${CT}_barrett_${dec}_$([ "$GPU_ALLOC" = 1 ] && echo gpu || echo cpu)" \
        || { echo "=== check FAILED for decoder=$dec"; RC=1; }
    done
    [ "$RC" = 0 ] || exit 1
    ;;
  run)
    TASK=$1 HAND=$2 DECODER=$3 SEED=$4 CHUNK=${5:-10} ROW=${6:-$3}
    START=$(( ${SLURM_ARRAY_TASK_ID:-0} * CHUNK ))
    OUT=$GETKITE_RUNS/task_policy/$TASK/$HAND/$ROW/seed_$SEED/chunk_$(printf %03d $START)_n$CHUNK
    if [ -f "$OUT/run_manifest.json" ] && grep -q '"status": "ok"' "$OUT/run_manifest.json"; then
      echo "done already: $OUT"; exit 0
    fi
    CK=(); CKPT=${GETKITE_DECODER_CKPT:-${GETKITE_CF3E_CKPT:-}}
    if [ "$DECODER" != kite ]; then
      [ -n "$CKPT" ] || { echo "DECODER=$DECODER needs GETKITE_DECODER_CKPT"; exit 1; }
      [ -f "$CKPT" ] || { echo "checkpoint $CKPT does not exist"; exit 1; }
      CK=(--checkpoint "$CKPT"); echo "row=$ROW checkpoint=$CKPT sha256=$(sha256sum "$CKPT" | cut -c1-16)"
    fi
    "$GETKITE_PY" scripts/run_task_policy.py --task "$TASK" --hand "$HAND" --seed "$SEED" --decoder "$DECODER" \
      "${CK[@]}" --start-index "$START" --count "$CHUNK" --device "$DEVICE" --out "$OUT"
    ;;
  shadow)
    # Diagnostic D1 (docs/task_policy_diagnostics_plan.md): KITE's decoder drives, ours (GETKITE_SHADOW_ROWS="name=ckpt,...")
    # are logged. SOURCE=policy|recorded; SEED is the policy seed (ignored for recorded).
    SOURCE=$1 HAND=$2 SEED=$3 CHUNK=${4:-10}
    START=$(( ${SLURM_ARRAY_TASK_ID:-0} * CHUNK ))
    : "${GETKITE_SHADOW_ROWS:?set GETKITE_SHADOW_ROWS=name=ckpt,...}"
    OUT=$GETKITE_RUNS/task_policy_shadow/$SOURCE/$HAND/seed_$SEED/chunk_$(printf %03d $START)_n$CHUNK
    if [ -f "$OUT/run_manifest.json" ] && grep -q '"status": "ok"' "$OUT/run_manifest.json"; then
      echo "done already: $OUT"; exit 0
    fi
    for kv in ${GETKITE_SHADOW_ROWS//,/ }; do echo "row=${kv%%=*} sha256=$(sha256sum "${kv#*=}" | cut -c1-16)"; done
    "$GETKITE_PY" scripts/run_decoder_shadow.py --source "$SOURCE" --hand "$HAND" --seed "$SEED" \
      --rows "$GETKITE_SHADOW_ROWS" --start-index "$START" --count "$CHUNK" --device "$DEVICE" --out "$OUT"
    ;;
  variant|probe)
    # T1-T3 (docs/task_policy_grasp_tests_plan.md). variant: our decoder (GETKITE_DECODER_CKPT) modified by
    # GETKITE_VARIANT_ARGS (e.g. "--fingers-from kite" or "--alpha-fingers 2"); probe: gain probe with GETKITE_SHADOW_ROWS
    # and GETKITE_CLOSING_JSON. NAME names the output folder.
    NAME=$1 HAND=$2 SEED=$3 CHUNK=${4:-10}
    START=$(( ${SLURM_ARRAY_TASK_ID:-0} * CHUNK ))
    OUT=$GETKITE_RUNS/task_policy_${STAGE}s/$HAND/$NAME/seed_$SEED/chunk_$(printf %03d $START)_n$CHUNK
    if [ -f "$OUT/run_manifest.json" ] && grep -q '"status": "ok"' "$OUT/run_manifest.json"; then
      echo "done already: $OUT"; exit 0
    fi
    if [ "$STAGE" = variant ]; then
      : "${GETKITE_DECODER_CKPT:?}"; echo "variant=$NAME args=${GETKITE_VARIANT_ARGS:-} sha256=$(sha256sum "$GETKITE_DECODER_CKPT" | cut -c1-16)"
      "$GETKITE_PY" scripts/run_decoder_variant.py variant --hand "$HAND" --seed "$SEED" --checkpoint "$GETKITE_DECODER_CKPT" \
        ${GETKITE_VARIANT_ARGS:-} --start-index "$START" --count "$CHUNK" --device "$DEVICE" --out "$OUT"
    else
      : "${GETKITE_SHADOW_ROWS:?}" "${GETKITE_CLOSING_JSON:?}"
      "$GETKITE_PY" scripts/run_decoder_variant.py probe --hand "$HAND" --seed "$SEED" --rows "$GETKITE_SHADOW_ROWS" \
        --closing-json "$GETKITE_CLOSING_JSON" --start-index "$START" --count "$CHUNK" --device "$DEVICE" --out "$OUT"
    fi
    ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "end=$(date -Is)"
