#!/bin/bash
# BW-1 live-sim CPU Spot box (selection s4000000 / report s5000000 / part-2 readout s6000000). Restores the packed live-sim
# environment (CF-3S's simenv.tar.gz, same absolute paths; platform-checked bit-identical to local runs), fetches the
# episode set and the checkpoints listed in $P/env/ckpts.txt ("<name> <s3 key>"), runs its share of $P/env/list_<SHARE>.txt
# ("<set> <hand> <row> <ep>") with bw1/one.sh, syncs outputs every 5 min, then terminates itself.
# NH (docs/newhand_live_proposal.md): BW1_JOB=nhs1 / newhand / fs (FS v2 live readout: 5 NH hands + B / W / A, which take
# v1's code path under the patch, F0) also fetch $P/env/nh_inputs.tar.gz (sha256 = newhand/nh_inputs.sha256)
# and apply the KITE patch + hand files (newhand/apply_kite_patch.sh). Both copy KITE's surface artifacts from $P/env/nh_artifacts/
# and check them against newhand/kite_artifacts.json (built off-box: a box build was killed at 32 vCPU, 2026-12-01 23:19).
# (2b) F3 of a LEAP body compares against the offline pool's hand dir: GETKITE_DATASET=$NHI/leap (inputs v2: leap/hands/<id>).
# nhs1 (stage 1, SET=shipped: KITE's shipped episodes) then runs F1 (check_f1.py -> $P/f1.json), runs the whole
# list without the preflight stop (a hand that crashes is a stage-1 result, not a box failure), then F2/F3 (check_j1_adapter.py)
# on each hand's recorded run <hand>/bnew_tail_s0/5 -> $P/f3.txt.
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
if [ "$SET" != shipped ]; then
for f in 100_franka_robotiq_object_suite_pick_place_high_level_fresh_s$SET.pt object_suite_main_paper_contacts_v1_fresh_s$SET.pt SHA256SUMS; do
  aws s3 cp --quiet "s3://$BUCKET/data/getkite_data/kite_fresh_s$SET/$f" "$H/$f" || { st "FAILED data $f"; bye; }; done
( cd "$H" && sha256sum -c SHA256SUMS ) || { st "FAILED data sha"; bye; }
fi
NHB=$S/wt_bundle/scripts/closed_loop_sim/newhand; NHI=$S/nh_in/nh_inputs
if [ "$BW1_JOB" = nhs1 ] || [ "$BW1_JOB" = newhand ] || [ "$BW1_JOB" = fs ]; then
  aws s3 cp --quiet "$P/env/nh_inputs.tar.gz" /root/nh_inputs.tar.gz || { st "FAILED nh inputs"; bye; }
  echo "$(cat $NHB/nh_inputs.sha256)  /root/nh_inputs.tar.gz" | sha256sum -c --quiet || { st "FAILED nh inputs sha"; bye; }
  mkdir -p $S/nh_in && tar -xzf /root/nh_inputs.tar.gz -C $S/nh_in || { st "FAILED nh inputs untar"; bye; }
  aws s3 cp --quiet --recursive "$P/env/nh_artifacts" $S/nh_in/art || { st "FAILED nh artifacts"; bye; }; ART=$S/nh_in/art
  bash $NHB/apply_kite_patch.sh $E $NHI/external $NHI/spider $NHI/menagerie $ART > /root/nh_patch.log 2>&1; rc=$?
  aws s3 cp --quiet /root/nh_patch.log "$P/boxes/$SHARE/nh_patch.log"
  [ $rc = 0 ] || { st "FAILED nh patch rc=$rc: $(tail -1 /root/nh_patch.log)"; bye; }
  if [ "$BW1_JOB" = nhs1 ]; then
    ( cd $E/kite && . $E/env.sh && PYTHONPATH=$S/wt_bundle/src:$PYTHONPATH GETKITE_EXTERNAL=$NHI/external \
        python $NHB/check_f1.py /root/f1.json > /root/f1.log 2>&1 ); aws s3 cp --quiet /root/f1.json "$P/f1.json"
    aws s3 cp --quiet /root/f1.log "$P/f1.log"; st "nh: F1 $(grep -c ' PASS' /root/f1.log) pass / $(grep -c ' FAIL' /root/f1.log) fail"
  fi
fi
mkdir -p "$E/ckpt" "$OUT"; aws s3 cp --quiet "$P/env/ckpts.txt" /root/ckpts.txt || { st "FAILED ckpts.txt"; bye; }
while read -r name key; do [ -n "$name" ] && { aws s3 cp --quiet "s3://$BUCKET/$key" "$E/ckpt/$name.pt" || { st "FAILED ckpt $name"; bye; }; }; done < /root/ckpts.txt
sha256sum "$E"/ckpt/*.pt | sed "s#$E/ckpt/##" > /root/ckpt_sha.txt; aws s3 cp --quiet /root/ckpt_sha.txt "$P/boxes/$SHARE/ckpt_sha.txt"
# optional: $P/env/ckpt_sha_expected.txt ("<sha256>  <name>.pt"); when present every listed checkpoint must match before any run
if aws s3 cp --quiet "$P/env/ckpt_sha_expected.txt" /root/ckpt_exp.txt 2>/dev/null; then
  ( cd "$E/ckpt" && sha256sum -c --quiet /root/ckpt_exp.txt ) || { st "FAILED ckpt sha"; bye; }; st "ckpt sha ok: $(wc -l < /root/ckpt_exp.txt) checkpoints"; fi
aws s3 cp --quiet "$P/env/list_$SHARE.txt" /root/list.txt || { st "FAILED list"; bye; }
# resume: runs already finished (done files) from a previous box of this share are restored and skipped
aws s3 sync --quiet "$P/runs" "$OUT/runs" --exclude '*' --include '*/done' || true
export PA_ROOT=$E PA_OUT=$OUT PA_DATA=$H
st "env ready; $(wc -l < /root/list.txt) runs"
( while sleep 300; do aws s3 sync --quiet --exclude '*.mp4' --exclude '*/hydra/*' "$OUT/runs" "$P/runs"; aws s3 cp --quiet "$OUT/progress.log" "$P/boxes/$SHARE/progress-$IID.log"; st "$(wc -l < "$OUT/progress.log" 2>/dev/null) done"; done ) &
if [ "$BW1_JOB" != nhs1 ]; then
head -1 /root/list.txt | xargs -L 1 bash "$S/wt_bundle/scripts/closed_loop_sim/bw1/one.sh"; first=$(head -1 /root/list.txt | awk '{print $2"/"$3"/"$4}')
grep -q "rc=0" "$OUT/runs/$first/done" || { aws s3 sync --quiet "$OUT/runs" "$P/preflight_fail_$SHARE"; st "FAILED preflight run $first: $(tail -2 $OUT/runs/$first/run.log | tr '\n' ' ')"; bye; }
st "preflight run ok: $first"
fi
NP=$(nproc)
if [ "$BW1_JOB" = nhs1 ] || [ "$BW1_JOB" = newhand ] || [ "$BW1_JOB" = fs ]; then  # NH sims peak ~1.8 GB each (measured): 1 per 2.5 GB of RAM
  M=$(awk '/MemTotal/{print int($2 / 1048576 / 2.5)}' /proc/meminfo); [ "$M" -lt "$NP" ] && NP=$M; st "nh: $NP parallel sims"; fi
xargs -P "$NP" -L 1 bash "$S/wt_bundle/scripts/closed_loop_sim/bw1/one.sh" < /root/list.txt
if [ "$BW1_JOB" = nhs1 ]; then
  for d in "$OUT"/runs/*/bnew_tail_s0/5; do h=$(basename $(dirname $(dirname $d)))
    ( cd $S/wt_bundle && . $E/env.sh && PYTHONPATH=$S/wt_bundle/src:$PYTHONPATH GETKITE_EXTERNAL=$NHI/external GETKITE_DATASET=$NHI/leap \
        python scripts/closed_loop_sim/check_j1_adapter.py --run $d > $d/j1_check.log 2>&1 ); echo "$h rc=$?" >> /root/f3.txt
  done; aws s3 cp --quiet /root/f3.txt "$P/f3.txt"; st "nh: F2/F3 $(grep -c 'rc=0' /root/f3.txt) pass of $(wc -l < /root/f3.txt)"
fi
aws s3 sync --quiet --exclude '*.mp4' --exclude '*/hydra/*' "$OUT/runs" "$P/runs"; aws s3 cp --quiet "$OUT/progress.log" "$P/boxes/$SHARE/progress-$IID.log"
st "ALLDONE $(grep -c rc=0 "$OUT/progress.log") rc=0 of $(wc -l < /root/list.txt)"; echo done | aws s3 cp - "$P/boxes/$SHARE/DONE"
bye
