#!/bin/bash
# Set up Janice's Oracle-Intent live simulator (get-ur-kite cf3e-evaluation 00341fe) on a fresh Linux CPU machine.
# Idempotent and non-interactive. See docs/closed_loop_sim.md. Mirrors the setup that reproduced her episode-55 results.
#
#   bash scripts/closed_loop_sim/setup_sim.sh <ROOT> [<decoder_dir>]
#
# <ROOT>         work dir; gets gk/ (getkite @ 00341fe), kite/ (KITE @ 1361595), gkd/ (dataset @ 83d9516), venv310/, env.sh
# <decoder_dir>  optional dir holding KITE's release.pt and dataset_meta.pt (e.g. a copy you already have); otherwise they are
#                downloaded with KITE's download_assets.py. Either way both are checked against the sha256 below.
# Needs: git, curl, uv (installed if missing), apt (for the EGL libraries; skipped when not root), ~6 GB disk.
# The rollout needs no GPU. Recording uses software EGL (Mesa).
set -euo pipefail
ROOT=${1:?usage: setup_sim.sh <ROOT> [<decoder_dir>]}; DEC=${2:-}
GK_COMMIT=00341fe1df31a36d7a53d4506b06bf67e44fa7a8        # Janice's cf3e-evaluation (read-only; never commit there)
KITE_COMMIT=136159544aea68f5e8b6cc64f17d221e825e3eee
GKD_COMMIT=83d951679927f0c88a866e186782a202447fbd43
RELEASE_SHA=a8c7deb740681863d06a5e7d112298b8cb05f933a988089202e8933b94af454d
META_SHA=6f85c30e3650e1a65f158198d6f3d2fb32b18ee3312cbacbfb78bfbac8babb52
mkdir -p "$ROOT"; ROOT=$(cd "$ROOT" && pwd); cd "$ROOT"

checkout() {  # <url> <dir> <commit>
  [ -d "$2/.git" ] || git clone -q "$1" "$2"
  git -C "$2" cat-file -e "$3^{commit}" 2>/dev/null || git -C "$2" fetch -q origin
  git -C "$2" checkout -q "$3"
}
checkout https://github.com/jaas-hands/get-ur-kite gk "$GK_COMMIT"   # private repo: needs your GitHub access
checkout https://github.com/helloqxwang/KITE.git kite "$KITE_COMMIT"
checkout https://github.com/jaas-hands/get-ur-kite-dataset gkd "$GKD_COMMIT"
# gk's third_party submodules are not used: KITE and the dataset are the clones above, wired up through env vars (env.sh).

if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then   # EGL for --record (demo_task.py forces MUJOCO_GL=egl on Linux)
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libegl-mesa0 libgl1-mesa-dri libgbm1 >/dev/null
else
  echo "note: not root / no apt; make sure libegl1 libegl-mesa0 libgl1-mesa-dri libgbm1 are installed" >&2
fi

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
[ -x venv310/bin/python ] || uv venv -q -p 3.10 venv310
. venv310/bin/activate
# KITE's runtime pins with CPU torch instead of cu128. Skipped: nvidia-*, triton (CUDA); manotorch, chumpy (MANO only).
grep -vE "^(nvidia-|triton|torch==|torchvision==|--extra-index-url|manotorch|chumpy)" kite/requirements.txt > req_cpu.txt
printf 'torch==2.9.1+cpu\ntorchvision==0.24.1+cpu\n' >> req_cpu.txt
uv pip install -q --no-deps --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r req_cpu.txt
uv pip install -q -r kite/requirements-download.txt          # gdown etc., for download_assets.py
if ! python -c "import pytorch3d.ops" 2>/dev/null; then       # CPU build of KITE's vendored pytorch3d (~4 min on 4 cores)
  uv pip install -q pip
  (cd kite && FORCE_CUDA=0 MAX_JOBS="$(nproc)" python -m pip install -q --no-deps --no-build-isolation ./third_party/pytorch3d)
fi
python -c "import torch; from pytorch3d.ops import sample_farthest_points as f; f(torch.rand(1,100,3), K=5)" \
  || { echo "pytorch3d check failed" >&2; exit 1; }

# assets: download_assets.py verifies every archive and file against asset_downloads.json's sha256
(cd kite && python download_assets.py --only runtime examples)
if [ -n "$DEC" ]; then
  mkdir -p kite/checkpoints/decoder
  for f in release.pt dataset_meta.pt; do [ -e "kite/checkpoints/decoder/$f" ] || cp "$DEC/$f" kite/checkpoints/decoder/; done
else
  (cd kite && python download_assets.py --only decoder)
fi
echo "$RELEASE_SHA  kite/checkpoints/decoder/release.pt" | sha256sum -c --quiet
echo "$META_SHA  kite/checkpoints/decoder/dataset_meta.pt" | sha256sum -c --quiet

cat > env.sh <<EOF
# source before every run
. $ROOT/venv310/bin/activate
export GETKITE_KITE_ROOT=$ROOT/kite KITE_ROOT=$ROOT/kite PYTHONPATH=$ROOT/gk/src:$ROOT/gkd
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled MUJOCO_GL=egl
export CLOSED_LOOP_SIM_ROOT=$ROOT
EOF
echo "setup done: source $ROOT/env.sh, then scripts/closed_loop_sim/verify_ep55.sh $ROOT <cf3e_long_hf/best.pt>"
