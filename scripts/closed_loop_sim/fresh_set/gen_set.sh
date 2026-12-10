#!/bin/bash
# fresh_set/gen_set.sh <seed>: one fresh Objects-Placing set, exactly the s4000000-s7000000 pipeline (freshN/gen_set.sh, the
# s3000000 launcher with only the seed changed; logs/gen_set.sh in kite_fresh_s7000000) with the code taken from this directory
# (merge_collect.py, validate_contacts.py, ycb_object_suite_test_order.json: byte-identical to the copies that made s2000000 -
# s7000000). New files only. Seeds: 8000000 (NH, docs/newhand_live_proposal.md), 9000000 (exp-6 gate), 9100000 (exp-6 Wuji x200,
# only if Anushka's side asks before any exp-6 live result), 11000000 (NH2, docs/nh2_live_plan.md), 13000000 (final untouched set, docs/leap_live_plan.md).
# Env: E = closed-loop-sim root (env.sh, kite/), G = work/log dir.
set -u
SEED=${1:?seed}; case $SEED in 8000000|9000000|9100000|11000000|13000000) ;; *) echo "bad seed $SEED"; exit 1;; esac
HERE=$(cd "$(dirname "$0")" && pwd); E=${E:?E}; G=${G:?G}; mkdir -p "$G"
. "$E/env.sh"; cd "$E/kite" || exit 1; M=$HERE/ycb_object_suite_test_order.json; H=$E/kite/experiment/data/high_level_policy
P=$H/100_franka_robotiq_object_suite_pick_place_high_level_fresh_s${SEED}.pt
C=$H/object_suite_main_paper_contacts_v1_fresh_s${SEED}.pt
{ [ -e "$P" ] || [ -e "$C" ]; } && { echo "refusing: output exists"; exit 2; }
for oc in "008_pudding_box 17" "024_bowl 17" "010_potted_meat_can 17" "025_mug 17" "004_sugar_box 16" "006_mustard_bottle 16"; do
  set -- $oc
  ( python experiment/collect_object_suite.py objects.manifest=$M dataset.seed=${SEED} dataset.num_trajectories_total=null \
      dataset.num_trajectories_per_object=$2 objects.collection_ids=[$1] dataset.save_training_pt=$G/collect_$1.pt \
      hydra.run.dir=$G/hydra_$1 > $G/collect_$1.log 2>&1; echo exit=$? >> $G/collect_$1.log ) &
done; wait
for f in $G/collect_*.log; do grep -q '^exit=0' $f || { echo "collect failed: $f"; exit 3; }; done
python -I $HERE/merge_collect.py $P $G/collect_008_pudding_box.pt $G/collect_024_bowl.pt $G/collect_010_potted_meat_can.pt \
  $G/collect_025_mug.pt $G/collect_004_sugar_box.pt $G/collect_006_mustard_bottle.pt > $G/merge.log 2>&1 || { echo merge failed; exit 4; }
PYTHONUNBUFFERED=1 python experiment/encode_contacts.py preprocess.source_pt=$P preprocess.output_path=$C hydra.run.dir=$G/hydra_encode > $G/encode.log 2>&1
echo exit=$? >> $G/encode.log; grep -q '^exit=0' $G/encode.log || { echo encode failed; exit 5; }
python -I $HERE/validate_contacts.py $C $P $H/object_suite_main_paper_contacts_v1_test.pt > $G/validate_contacts.txt 2>&1 || { echo validate failed; exit 6; }
( cd $H && sha256sum $(basename $P) $(basename $C) ) > $G/SHA256SUMS
echo GEN_${SEED}_DONE
