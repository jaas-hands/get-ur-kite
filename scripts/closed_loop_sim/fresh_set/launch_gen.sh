#!/bin/bash
# launch_gen.sh <repo dir> <commit> <tag> <hours> <seed>...: one CPU Spot box running gen_userdata.sh for the given seeds.
# env GETKITE_AWS_*, GEN_TYPES (default "c7i.8xlarge m7i.8xlarge c6i.8xlarge m6i.8xlarge"); every default subnet tried per type.
# GEN_MARKET=ondemand (default spot): an On-Demand box instead (separate vCPU quota; no Spot reclaim). gen-s91, 2026-12-02.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${GETKITE_AWS_ACCESS_KEY_ID:-}" ]; then
  export AWS_ACCESS_KEY_ID="$GETKITE_AWS_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$GETKITE_AWS_SECRET_ACCESS_KEY"; unset AWS_SESSION_TOKEN
fi
export AWS_DEFAULT_REGION="${GETKITE_AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}"
repo=$1 c=$2 tag=$3 hours=$4; shift 4; seeds="$*"
B="getkite-$(aws sts get-caller-identity --query Account --output text)-$AWS_DEFAULT_REGION"; P="s3://$B/checks/$tag"
t=$(mktemp -d); git -C "$repo" bundle create -q "$t/c.bundle" "$c" 2>/dev/null || git -C "$repo" bundle create -q "$t/c.bundle" HEAD
aws s3 cp --quiet "$t/c.bundle" "$P/code_$c.bundle"; rm -rf "$t"
img=$(aws ssm get-parameter --query Parameter.Value --output text --name /aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id)
subnets=$(aws ec2 describe-subnets --filters Name=default-for-az,Values=true --query 'Subnets[].SubnetId' --output text)
ud=$(sed -e "s|__BUCKET__|$B|" -e "s|__SEEDS__|$seeds|" -e "s|__HOURS__|$hours|" -e "s|__COMMIT__|$c|" -e "s|__TAG__|$tag|" "$HERE/gen_userdata.sh")
mkt=(--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
[ "${GEN_MARKET:-spot}" = ondemand ] && mkt=()
for ty in ${GEN_TYPES:-c7i.8xlarge m7i.8xlarge c6i.8xlarge m6i.8xlarge}; do for sn in $subnets; do
  if out=$(aws ec2 run-instances --image-id "$img" --instance-type "$ty" --count 1 --subnet-id "$sn" \
      "${mkt[@]}" \
      --instance-initiated-shutdown-behavior terminate --iam-instance-profile Name=getkite-ec2 \
      --metadata-options HttpTokens=required,HttpEndpoint=enabled \
      --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=60,VolumeType=gp3,DeleteOnTermination=true}' \
      --tag-specifications "ResourceType=instance,Tags=[{Key=project,Value=getkite},{Key=job,Value=$tag},{Key=Name,Value=getkite-gen-$tag}]" \
      --user-data "$ud" --query 'Instances[0].[InstanceId,InstanceType,Placement.AvailabilityZone]' --output text 2>&1); then
    echo "launched $tag: $out"; exit 0
  fi
done; done
echo "NO CAPACITY for $tag"; exit 1
