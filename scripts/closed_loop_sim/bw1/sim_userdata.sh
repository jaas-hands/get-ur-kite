#!/bin/bash
# BW-1 live-sim CPU Spot box (selection s4000000 / report s5000000 / part-2 readout s6000000). Restores the packed live-sim
# environment (CF-3S's simenv.tar.gz, same absolute paths; platform-checked bit-identical to local runs), fetches the
# episode set and the checkpoints listed in $P/env/ckpts.txt ("<name> <s3 key>"), runs its share of $P/env/list_<SHARE>.txt
# ("<set> <hand> <row> <ep>") with bw1/one.sh, syncs outputs every 5 min, then terminates itself.
# Filled in by bw1/launch_sims.sh: __BUCKET__ __TASK__ __SHARE__ __HOURS__ __COMMIT__ __SET__ __JOB__
set -uo pipefail
BUCKET="__BUCKET__"; TASK="__TASK__"; SHARE="__SHARE__"; HOURS="__HOURS__"; COMMIT="__COMMIT__"; SET="__SET__"; export BW1_JOB="__JOB__"
shutdown -h "+$((HOURS * 60))"
exec > >(tee -a /var/log/bw1sim.log) 2>&1
export HOME=/root DEBIAN_FRONTEND=noninteractive
S=/tmp/claude-0/-home-user-get-ur-kite/ed0e228b-20b9-503e-82b5-4ef58d38307c/scratchpad; E=$S/ep55; P="s3://$BUCKET/checks/$TASK"
H=$E/kite/experiment/data/high_level_policy; OUT=$S/bw1sim/$TASK
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 21600")
IID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)
apt-get update -qq; apt-get install -y -qq awscli git libegl1 libegl-mesa0 libgl1 libglx0 libglx-mesa0 libgl1-mesa-dri libgbm1 libosmesa6 >/dev/null
st() { echo "[$(date -u +%FT%TZ)] $IID share $SHARE: $*" >> /root/status.txt; aws s3 cp --quiet /root/status.txt "$P/boxes/$SHARE/status.txt"; }
bye() { aws s3 cp --quiet /var/log/bw1sim.log "$P/boxes/$SHARE/boot-$IID.log"; shutdown -h now; exit 0; }
st "boot $(nproc) vCPU"
aws s3 cp --quiet "s3://$BUCKET/checks/cf3s-wide-s2000000/env/simenv.tar.gz" - | tar -xz -C / || { st "FAILED env"; bye; }
ln -sfn /root/.local/share/uv/python/cpython-3.10.20-linux-x86_64-gnu /root/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu
( . "$E/env.sh" && python -c "import mujoco, torch, numpy" ) || { st "FAILED preflight import"; bye; }
rm -rf "$S/wt_bundle"; aws s3 cp --quiet "$P/env/code_$COMMIT.bundle" /root/code.bundle && git clone -q /root/code.bundle "$S/wt_bundle" && git -C "$S/wt_bundle" checkout -q "$COMMIT" || { st "FAILED code"; bye; }
for f in 100_franka_robotiq_object_suite_pick_place_high_level_fresh_s$SET.pt object_suite_main_paper_contacts_v1_fresh_s$SET.pt SHA256SUMS; do
  aws s3 cp --quiet "s3://$BUCKET/data/getkite_data/kite_fresh_s$SET/$f" "$H/$f" || { st "FAILED data $f"; bye; }; done
( cd "$H" && sha256sum -c SHA256SUMS ) || { st "FAILED data sha"; bye; }
mkdir -p "$E/ckpt" "$OUT"; aws s3 cp --quiet "$P/env/ckpts.txt" /root/ckpts.txt || { st "FAILED ckpts.txt"; bye; }
while read -r name key; do [ -n "$name" ] && { aws s3 cp --quiet "s3://$BUCKET/$key" "$E/ckpt/$name.pt" || { st "FAILED ckpt $name"; bye; }; }; done < /root/ckpts.txt
sha256sum "$E"/ckpt/*.pt | sed "s#$E/ckpt/##" > /root/ckpt_sha.txt; aws s3 cp --quiet /root/ckpt_sha.txt "$P/boxes/$SHARE/ckpt_sha.txt"
# optional: $P/env/ckpt_sha_expected.txt ("<sha256>  <name>.pt"); when present every listed checkpoint must match before any run
# (lines as in extender 834e317 / 437608e; added here for the D1-bv live check, 2026-12-03)
if aws s3 cp --quiet "$P/env/ckpt_sha_expected.txt" /root/ckpt_exp.txt 2>/dev/null; then
  ( cd "$E/ckpt" && sha256sum -c --quiet /root/ckpt_exp.txt ) || { st "FAILED ckpt sha"; bye; }; st "ckpt sha ok: $(wc -l < /root/ckpt_exp.txt) checkpoints"; fi
aws s3 cp --quiet "$P/env/list_$SHARE.txt" /root/list.txt || { st "FAILED list"; bye; }
# resume: runs already finished (done files) from a previous box of this share are restored and skipped
aws s3 sync --quiet "$P/runs" "$OUT/runs" --exclude '*' --include '*/done' || true
export PA_ROOT=$E PA_OUT=$OUT PA_DATA=$H
st "env ready; $(wc -l < /root/list.txt) runs"
( while sleep 300; do aws s3 sync --quiet --exclude '*.mp4' --exclude '*/hydra/*' "$OUT/runs" "$P/runs"; aws s3 cp --quiet "$OUT/progress.log" "$P/boxes/$SHARE/progress-$IID.log"; st "$(wc -l < "$OUT/progress.log" 2>/dev/null) done"; done ) &
head -1 /root/list.txt | xargs -L 1 bash "$S/wt_bundle/scripts/closed_loop_sim/bw1/one.sh"; first=$(head -1 /root/list.txt | awk '{print $2"/"$3"/"$4}')
grep -q "rc=0" "$OUT/runs/$first/done" || { aws s3 sync --quiet "$OUT/runs" "$P/preflight_fail_$SHARE"; st "FAILED preflight run $first: $(tail -2 $OUT/runs/$first/run.log | tr '\n' ' ')"; bye; }
st "preflight run ok: $first"
xargs -P "$(nproc)" -L 1 bash "$S/wt_bundle/scripts/closed_loop_sim/bw1/one.sh" < /root/list.txt
aws s3 sync --quiet --exclude '*.mp4' --exclude '*/hydra/*' "$OUT/runs" "$P/runs"; aws s3 cp --quiet "$OUT/progress.log" "$P/boxes/$SHARE/progress-$IID.log"
st "ALLDONE $(grep -c rc=0 "$OUT/progress.log") rc=0 of $(wc -l < /root/list.txt)"; echo done | aws s3 cp - "$P/boxes/$SHARE/DONE"
bye
