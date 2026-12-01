#!/bin/bash
# Launch BW-1 live-sim CPU Spot boxes. The caller has uploaded to s3://<bucket>/checks/<task>/env/: list_<share>.txt
# ("<set> <hand> <row> <ep>" per line) and ckpts.txt ("<name> <s3 key>"); this uploads the code bundle and starts one box
# per share. Usage: BW1_JOB=<selection|report|part2|check> launch_sims.sh <repo dir> <commit> <task> <set> <hours> <share> ...
#   env GETKITE_AWS_* (as aws.sh), SIM_TYPES (default "c7i.8xlarge m7i.8xlarge c6i.8xlarge m6i.8xlarge"); every default
#   subnet (AZ) is tried per type.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${GETKITE_AWS_ACCESS_KEY_ID:-}" ]; then
  export AWS_ACCESS_KEY_ID="$GETKITE_AWS_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$GETKITE_AWS_SECRET_ACCESS_KEY"; unset AWS_SESSION_TOKEN
fi
export AWS_DEFAULT_REGION="${GETKITE_AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}"
repo=$1 c=$2 task=$3 set_=$4 hours=$5; shift 5
: "${BW1_JOB:?set BW1_JOB (selection | report | part2 | check)}"
B="getkite-$(aws sts get-caller-identity --query Account --output text)-$AWS_DEFAULT_REGION"; P="s3://$B/checks/$task"
t=$(mktemp -d); git -C "$repo" bundle create -q "$t/c.bundle" "$c" HEAD 2>/dev/null || git -C "$repo" bundle create -q "$t/c.bundle" HEAD
aws s3 cp --quiet "$t/c.bundle" "$P/env/code_$c.bundle"; rm -rf "$t"
img=$(aws ssm get-parameter --query Parameter.Value --output text --name /aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id)
subnets=$(aws ec2 describe-subnets --filters Name=default-for-az,Values=true --query 'Subnets[].SubnetId' --output text)
for share in "$@"; do
  ud=$(sed -e "s|__BUCKET__|$B|" -e "s|__TASK__|$task|" -e "s|__SHARE__|$share|" -e "s|__HOURS__|$hours|" -e "s|__COMMIT__|$c|" \
           -e "s|__SET__|$set_|" -e "s|__JOB__|$BW1_JOB|" "$HERE/sim_userdata.sh")
  ok=0
  for ty in ${SIM_TYPES:-c7i.8xlarge m7i.8xlarge c6i.8xlarge m6i.8xlarge}; do for sn in $subnets; do
    if out=$(aws ec2 run-instances --image-id "$img" --instance-type "$ty" --count 1 --subnet-id "$sn" \
        --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}' \
        --instance-initiated-shutdown-behavior terminate --iam-instance-profile Name=getkite-ec2 \
        --metadata-options HttpTokens=required,HttpEndpoint=enabled \
        --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=60,VolumeType=gp3,DeleteOnTermination=true}' \
        --tag-specifications "ResourceType=instance,Tags=[{Key=project,Value=getkite},{Key=job,Value=$task-$share},{Key=Name,Value=getkite-sim-$task-$share}]" \
        --user-data "$ud" --query 'Instances[0].[InstanceId,InstanceType,Placement.AvailabilityZone]' --output text 2>&1); then
      echo "launched $task share $share: $out"; ok=1; break 2
    fi
  done; done
  [ $ok = 1 ] || echo "NO CAPACITY for $task share $share"
done
