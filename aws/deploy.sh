#!/usr/bin/env bash
# One-command deploy. Prereqs: aws-cli configured, sam-cli installed.
#   $ aws configure          # set credentials + default region
#   $ brew install aws-sam-cli   # or follow Apple's SAM install docs
#
# Then:
#   $ ./deploy.sh                # first deploy (interactive)
#   $ ./deploy.sh ci             # subsequent deploys (non-interactive)
set -euo pipefail

cd "$(dirname "$0")"

STACK_NAME="${STACK_NAME:-datalake-audit}"
REGION="${AWS_REGION:-ap-south-1}"

echo "[deploy] stack=${STACK_NAME}  region=${REGION}"
sam build --use-container=false

if [[ "${1:-}" == "ci" ]]; then
    sam deploy \
        --stack-name "${STACK_NAME}" \
        --region "${REGION}" \
        --capabilities CAPABILITY_IAM \
        --resolve-s3 \
        --no-confirm-changeset \
        --no-fail-on-empty-changeset
else
    sam deploy --guided \
        --stack-name "${STACK_NAME}" \
        --region "${REGION}" \
        --capabilities CAPABILITY_IAM
fi

URL=$(aws cloudformation describe-stacks \
    --stack-name "${STACK_NAME}" --region "${REGION}" \
    --query "Stacks[0].Outputs[?OutputKey=='EndpointUrl'].OutputValue" \
    --output text)

echo ""
echo "  Endpoint URL:  ${URL}"
echo "  -> set AWS_ENDPOINT in DatalakeFaceDemo/App.tsx to the above"
echo ""
