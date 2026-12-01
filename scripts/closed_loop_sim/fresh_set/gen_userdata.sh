#!/bin/bash
# CPU Spot box: makes fresh sets with fresh_set/gen_set.sh (one process per object per set, sets in parallel) in the packed
# live-sim environment (simenv.tar.gz; KITE 1361595, release.pt, CPU), then uploads each set to
# s3://<bucket>/data/getkite_data/kite_fresh_s<seed>/ (the two files, SHA256SUMS, logs/) - refusing if that prefix already
# holds a file - and terminates itself. Filled in by launch_gen.sh: __BUCKET__ __SEEDS__ __HOURS__ __COMMIT__ __TAG__
set -uo pipefail
BUCKET="__BUCKET__"; SEEDS="__SEEDS__"; HOURS="__HOURS__"; COMMIT="__COMMIT__"; TAG="__TAG__"
shutdown -h "+$((HOURS * 60))"
exec > >(tee -a /var/log/gen.log) 2>&1
export HOME=/root DEBIAN_FRONTEND=noninteractive
S=/tmp/claude-0/-home-user-get-ur-kite/ed0e228b-20b9-503e-82b5-4ef58d38307c/scratchpad; export E=$S/ep55; P="s3://$BUCKET/checks/$TAG"
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 21600")
IID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)
apt-get update -qq; apt-get install -y -qq awscli git libegl1 libegl-mesa0 libgl1 libglx0 libglx-mesa0 libgl1-mesa-dri libgbm1 libosmesa6 >/dev/null
st() { echo "[$(date -u +%FT%TZ)] $IID: $*" >> /root/status.txt; aws s3 cp --quiet /root/status.txt "$P/status.txt"; }
bye() { aws s3 cp --quiet /var/log/gen.log "$P/boot-$IID.log"; shutdown -h now; exit 0; }
st "boot $(nproc) vCPU; seeds $SEEDS; commit $COMMIT"
for s in $SEEDS; do aws s3 ls "s3://$BUCKET/data/getkite_data/kite_fresh_s$s/" >/dev/null 2>&1 && { st "REFUSED: kite_fresh_s$s exists"; bye; }; done
aws s3 cp --quiet "s3://$BUCKET/checks/cf3s-wide-s2000000/env/simenv.tar.gz" - | tar -xz -C / || { st "FAILED env"; bye; }
ln -sfn /root/.local/share/uv/python/cpython-3.10.20-linux-x86_64-gnu /root/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu
( . "$E/env.sh" && python -c "import mujoco, torch, numpy" ) || { st "FAILED preflight import"; bye; }
rm -rf /root/code; aws s3 cp --quiet "$P/code_$COMMIT.bundle" /root/code.bundle && git clone -q /root/code.bundle /root/code && git -C /root/code checkout -q "$COMMIT" || { st "FAILED code"; bye; }
GS=/root/code/scripts/closed_loop_sim/fresh_set/gen_set.sh; st "env ready; gen_set.sh sha256 $(sha256sum $GS | cut -c1-16)"
( while sleep 300; do for s in $SEEDS; do aws s3 sync --quiet --exclude '*.pt' --exclude 'hydra_*' /root/gen_$s "$P/s$s/logs"; done; st "running"; done ) &
# wait for the generation jobs only (a bare `wait` also waited for the sync loop above and never returned: gen-s8-s9, 2026-12-01)
PIDS=(); for s in $SEEDS; do ( G=/root/gen_$s bash $GS $s > /root/gen_$s.out 2>&1; echo "exit=$?" >> /root/gen_$s.out ) & PIDS+=($!); done; wait "${PIDS[@]}"
H=$E/kite/experiment/data/high_level_policy
for s in $SEEDS; do
  G=/root/gen_$s; D="s3://$BUCKET/data/getkite_data/kite_fresh_s$s"; cp /root/gen_$s.out $G/
  if grep -q "^GEN_${s}_DONE" /root/gen_$s.out; then
    cp $GS $G/gen_set.sh
    for f in 100_franka_robotiq_object_suite_pick_place_high_level_fresh_s$s.pt object_suite_main_paper_contacts_v1_fresh_s$s.pt; do aws s3 cp --quiet $H/$f $D/$f; done
    aws s3 cp --quiet $G/SHA256SUMS $D/SHA256SUMS
    for f in $G/collect_*.log $G/merge.log $G/encode.log $G/validate_contacts.txt $G/gen_set.sh $G/gen_$s.out; do aws s3 cp --quiet $f $D/logs/$(basename $f); done
    st "s$s uploaded: $(tr '\n' ' ' < $G/SHA256SUMS)"
  else st "s$s FAILED: $(tail -2 /root/gen_$s.out | tr '\n' ' ')"; aws s3 sync --quiet --exclude '*.pt' --exclude 'hydra_*' $G "$P/s$s/failed"; fi
done
st "ALLDONE"; echo done | aws s3 cp - "$P/DONE"; bye
