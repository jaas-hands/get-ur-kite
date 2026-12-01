#!/bin/bash
# BW-1 part 3 PF test box, CPU (from bw1_smoke_userdata.sh; tests only, no training run: same environment and data). Boot script for a GETyourKITE training machine (EC2 Spot, AWS Deep Learning Base GPU AMI, Ubuntu 22.04).
# Filled in by infra/aws/train.sh. Runs one or more train_joint configs side by side on this machine's GPU, then the
# machine shuts itself down (shutdown = terminate). Safe to relaunch: every run resumes from its last.pt in S3.
#
# S3 layout (bucket __BUCKET__):
#   code/<commit>.tar.gz           get-ur-kite at the pinned commit (the repo is private, so it is shipped as a tarball)
#   data/dataset/                  -> $GETKITE_DATASET  (get-ur-kite-dataset data/: hands, examples/kite_code, splits, prim)
#   data/getkite_data/             -> $GETKITE_DATA     (multifamily_pilot, multifamily_10x, multifamily_heldout)
#   data/external/                 -> $GETKITE_EXTERNAL (external hands + Shadow; evaluation only)
#   kite/                          -> overlaid on a KITE checkout at 1361595 (assets/, checkpoints/decoder/release.pt)
#   runs/<run>/                    -> $GETKITE_RUNS/<run> (teachers' best.pt; each training run's dir, synced both ways)
#   jobs/<job>/                    status.txt, train logs, nvidia-smi samples
set -uo pipefail
BUCKET="__BUCKET__"; JOB="__JOB__"; RUNS="__RUNS__"; COMMIT="__COMMIT__"; MAX_HOURS="__MAX_HOURS__"
DATASET_COMMIT=6b3ecfa; KITE_COMMIT=136159544aea68f5e8b6cc64f17d221e825e3eee
shutdown -h "+$((MAX_HOURS * 60))"                      # hard cap: never bill past this
exec > >(tee -a /var/log/getkite-train.log) 2>&1
export HOME=/root DEBIAN_FRONTEND=noninteractive
W=/opt/gk; mkdir -p "$W"; cd "$W"
S3="s3://$BUCKET"
md() { curl -s -H "X-aws-ec2-metadata-token: $TOKEN" "http://169.254.169.254/latest/meta-data/$1"; }
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 21600")
IID=$(md instance-id); ITYPE=$(md instance-type)
command -v aws >/dev/null || { apt-get update -qq && apt-get install -y -qq awscli; }
status() { echo "[$(date -u +%FT%TZ)] $IID $ITYPE: $*" | tee -a "$W/status.txt"; aws s3 cp --quiet "$W/status.txt" "$S3/jobs/$JOB/status.txt" || true; }
fail() { status "FAILED: $*"; aws s3 cp --quiet /var/log/getkite-train.log "$S3/jobs/$JOB/boot-$IID.log"; shutdown -h now; exit 1; }
status "boot; runs: $RUNS; commit $COMMIT"
status "cpu box: $(nproc) vCPU, $(free -g | awk '/Mem/{print $2}') GB"

# --- code and environment -------------------------------------------------------------------------------------------
aws s3 cp --quiet "$S3/code/db0677e.bundle" her.bundle && git clone -q her.bundle gkh && git -C gkh checkout -q db0677e || fail "her db0677e checkout"
# a git bundle (train.sh pack uploads one) gives a real checkout, so provenance.json records model_repo.head
if aws s3 cp --quiet "$S3/code/$COMMIT.bundle" code.bundle 2>/dev/null; then
  git clone -q code.bundle gk && git -C gk checkout -q "$COMMIT" || fail "checkout $COMMIT from bundle"
else
  aws s3 cp --quiet "$S3/code/$COMMIT.tar.gz" code.tgz || fail "no code tarball for $COMMIT"
  mkdir -p gk && tar -xzf code.tgz -C gk
fi
git clone -q https://github.com/jaas-hands/get-ur-kite-dataset gkd && git -C gkd checkout -q "$DATASET_COMMIT" || fail "dataset repo"
git clone -q https://github.com/helloqxwang/KITE kite && git -C kite checkout -q "$KITE_COMMIT" || fail "KITE repo"
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH="$HOME/.local/bin:$PATH"
uv venv -q -p 3.12 venv || fail "python 3.12"
. venv/bin/activate
uv pip install -q -r gk/requirements-decoder-lock.txt || fail "lock install"
uv pip install -q -e gkd --no-deps && uv pip install -q -e gk --no-deps || fail "editable installs"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || fail "torch import"
status "env ready: $(python -c 'import torch; print(torch.__version__)')"

# --- data, KITE assets, teachers, run dirs ------------------------------------------------------------------------------
export GETKITE_DATASET=$W/data/dataset GETKITE_DATA=$W/data/getkite_data GETKITE_EXTERNAL=$W/data/external
export KITE_ROOT=$W/kite GETKITE_RUNS=$W/runs PYTHONPATH=$W/gk/src:$W/gkd
# Checkpoints (CF-3e, teachers) store absolute paths from the original cluster in their config: point them here.
mkdir -p /home/asv48/code/uni-kite && ln -sfn "$KITE_ROOT" /home/asv48/code/uni-kite/KITE && ln -sfn "$GETKITE_RUNS" /home/asv48/code/uni-kite/getkite_runs
aws s3 sync --quiet "$S3/data/dataset" "$GETKITE_DATASET" || fail "data/dataset"
aws s3 sync --quiet "$S3/data/getkite_data" "$GETKITE_DATA" || fail "data/getkite_data"
aws s3 sync --quiet "$S3/kite" "$KITE_ROOT" || fail "kite assets"
[ -f "$KITE_ROOT/checkpoints/decoder/release.pt" ] || fail "release.pt missing"
# A run is "<config>" (out_dir from the config) or "<out>:<config>:<total_steps>" (an extension: train <config> into run dir
# <out>, e.g. a copy of a finished 100k run with DONE removed, with total_steps overridden; resumes from <out>/last.pt).
out_of() { echo "${1%%:*}"; }
cfg_of() { case "$1" in *:*) local x=${1#*:}; echo "${x%%:*}";; *) echo "$1";; esac; }
NEED=$( (for r in $RUNS; do grep -o '\${GETKITE_RUNS}/[^/"]*' "gk/configs/decoder/scratch/$(cfg_of "$r").json"; done | sed 's#.*}/##'
        for r in $RUNS; do out_of "$r"; done) | sort -u)
NEED="set_bridge_zworld_c3_20k_b bw1_hf_s2"  # tests: the set bridge config and the PF base (bw1_hf_s2 snap_100000_raw)
for d in $NEED; do aws s3 sync --quiet "$S3/runs/$d" "$GETKITE_RUNS/$d"; done
# Stage-2 prim_x data (dataset repo prim-x branch) is kept apart from data/dataset; only configs that use it pull it
if grep -qs 'GETKITE_DATASET}/prim_x' $(for r in $RUNS; do echo "gk/configs/decoder/scratch/$(cfg_of "$r").json"; done); then
  aws s3 sync --quiet "$S3/data/primx_stage2/prim_x" "$GETKITE_DATASET/prim_x" || fail "data/primx_stage2"
fi
status "data synced; run dirs: $(echo $NEED | tr '\n' ' ')"

# --- part-3 tests ------------------------------------------------------------------------------------------------------
export GK=$W/gk GKD=$W/gkd OUT=$W/smoke_out EXT_TJ=$W/ext_train_joint_373f97e.py
aws s3 cp --quiet "$S3/code/ext_train_joint_373f97e.py" "$EXT_TJ" || fail "extender train_joint source"
( while sleep 120; do aws s3 sync --quiet "$OUT" "$S3/checks/bw1pf-tests/$COMMIT"; done ) &
status "pf tests start"
bash gk/scripts/decoder/dlevels/bw1_smoke/pf_smoke.sh > "$W/pf_smoke.log" 2>&1
cp "$W/pf_smoke.log" "$OUT/"; aws s3 sync --quiet "$OUT" "$S3/checks/bw1pf-tests/$COMMIT"
status "pf tests ended: $(tail -1 $W/pf_smoke.log)"
aws s3 cp --quiet /var/log/getkite-train.log "$S3/jobs/$JOB/boot-$IID.log"
shutdown -h now
