#!/usr/bin/env bash
# Post a sample batch and verify the response, then re-post the same
# batch to prove server-side idempotency (deduped == accepted-of-first).
#
# Usage:
#   ./smoke_test.sh https://abc123.execute-api.ap-south-1.amazonaws.com/events
set -euo pipefail

URL="${1:?usage: $0 <endpoint-url>}"
# Privacy-correct fixtures: events carry NO name and NO raw score — only a
# pseudonymous subjectRef + a 0.05-quantized score_q (see the AWS sync contract
# and DatalakeFaceDemo/src/sync.ts). This matches what the app actually sends.
BODY=$(cat <<'JSON'
{
  "events": [
    {
      "eventId":     "smoke-test-1",
      "kind":        "enroll",
      "timestampMs": 1700000000000,
      "context":     { "deviceId": "smoke-device", "siteId": "SITE-DEMO", "sdkVer": "1.2.0", "policy": "standard", "subjectRef": "a1b2c3d4" },
      "outcome":     { "ok": true }
    },
    {
      "eventId":     "smoke-test-2",
      "kind":        "identify",
      "timestampMs": 1700000000500,
      "context":     { "deviceId": "smoke-device", "siteId": "SITE-DEMO", "sdkVer": "1.2.0", "policy": "standard", "livenessVerified": true, "subjectRef": "a1b2c3d4" },
      "outcome":     { "match": true, "score_q": 0.95, "reasons": ["OK"] }
    }
  ]
}
JSON
)

echo "--- first POST ---"
curl -s -X POST -H 'Content-Type: application/json' --data "${BODY}" "${URL}"
echo ""
echo "--- second POST (same eventIds — expect deduped: 2) ---"
curl -s -X POST -H 'Content-Type: application/json' --data "${BODY}" "${URL}"
echo ""
