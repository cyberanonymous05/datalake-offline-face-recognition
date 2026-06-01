# Datalake 3.0 — AWS Sync Endpoint

This directory implements the **"sync with AWS server after network
connectivity is restored, then purge local data"** mandatory deliverable
from the hackathon brief.

## What's in here

| File              | Role                                                              |
|-------------------|-------------------------------------------------------------------|
| `lambda/index.mjs`| The receiver. Validates batches, idempotent writes to DynamoDB.   |
| `template.yaml`   | AWS SAM template: HTTP API + Lambda + DynamoDB, IAM-scoped.       |
| `deploy.sh`       | One-command deploy (`sam build && sam deploy`).                   |
| `local-server.mjs`| Same wire contract; runs on Node, no AWS account needed (demo).   |
| `smoke_test.sh`   | Two POSTs to prove idempotent dedupe.                             |

## Architecture

```
              [ phone / RN app ]
                     │
                     │  (offline: events queue in AsyncStorage)
                     │
   ──── network restored ────►
                     │
                     │  HTTPS POST  /events
                     │  body: { events: [ {eventId,...}, ... ] }
                     ▼
            ┌─────────────────────┐
            │  AWS HTTP API       │   (regional, ap-south-1 by default)
            │  + automatic TLS    │
            └──────────┬──────────┘
                       │ invoke
                       ▼
            ┌─────────────────────┐
            │  Lambda receiver    │   nodejs20.x, arm64, 256 MB
            │  (lambda/index.mjs) │
            └──────────┬──────────┘
                       │ PutItem  ConditionExpression:
                       │   attribute_not_exists(eventId)
                       ▼
            ┌─────────────────────┐
            │  DynamoDB           │   PAY_PER_REQUEST,
            │  DatalakeAuditEvents│   PK = eventId
            └─────────────────────┘
```

### Why DynamoDB + ConditionExpression

The phone queue lives in AsyncStorage. If the device drops the network
mid-POST, the app retries the **same** batch (same `eventId`s). The
`ConditionExpression: attribute_not_exists(eventId)` makes the server
silently dedupe — `ConditionalCheckFailedException` is counted, not
treated as an error. So retries are safe by construction; we never need
client-side "did the server already see this?" round-trips.

### Wire format

```ts
type AuditEvent = {
  eventId:     string;   // client-generated, idempotency key
  kind:        'enroll' | 'identify' | 'liveness';
  timestampMs: number;
  context:     object;   // e.g. { name: "Adesh", livenessVerified: true }
  outcome:     object;   // e.g. { match: true, score: 0.926 }
};
type Request  = { events: AuditEvent[] };           // max 500 events
type Response = { accepted: number; deduped: number };
```

This matches `DatalakeFaceDemo/SyncQueue.ts` byte-for-byte.

## Deploy

### Real AWS (production path)

```bash
# one-time: install + configure
brew install awscli aws-sam-cli
aws configure   # access key, secret, region (ap-south-1 = Mumbai)

# deploy
cd aws
./deploy.sh    # first time: interactive, asks stack name / region
./deploy.sh ci # subsequent: non-interactive, for CI
```

The script prints:

```
Endpoint URL:  https://<id>.execute-api.ap-south-1.amazonaws.com/events
```

Open `DatalakeFaceDemo/App.tsx`, replace the `AWS_ENDPOINT` value with
that URL, rebuild the app once, install. Sync is then live.

### Smoke test

```bash
./smoke_test.sh https://<id>.execute-api.ap-south-1.amazonaws.com/events
# expect:
#   first POST  → { accepted: 2, deduped: 0 }
#   second POST → { accepted: 0, deduped: 2 }   ← idempotent
```

### Local mock (no AWS account)

For the recorded demo + judges who want to see the flow without
provisioning real AWS:

```bash
node aws/local-server.mjs                       # listens on :3001
# then on the phone:
#   Android:  adb reverse tcp:3001 tcp:3001
#             AWS_ENDPOINT = 'http://localhost:3001/events'
#   iOS sim:  AWS_ENDPOINT = 'http://localhost:3001/events'
#   iOS real: AWS_ENDPOINT = 'http://<your-mac-LAN-ip>:3001/events'
```

Mock supports `GET /events` for visual inspection of what landed:

```bash
curl http://localhost:3001/events   # { count: N, events: [...] }
```

## Cost (production deploy)

For the hackathon scale (a few hundred events per day per device):

| Service       | Free-tier covers? | Estimated monthly cost at 100 devices |
|---------------|-------------------|----------------------------------------|
| HTTP API      | 1M req / month    | $0                                     |
| Lambda        | 1M req + 400k GB-s| $0                                     |
| DynamoDB      | 25 GB + 25 RCU/WCU| < $1                                   |

All resources are PAY_PER_REQUEST, so an idle stack costs $0.

## Teardown

```bash
aws cloudformation delete-stack --stack-name datalake-audit --region ap-south-1
```

## Notes for the evaluator

- The function executes in a regional AWS account, with API Gateway
  managing TLS termination + DDoS protection. No keys / secrets in the
  client; the URL is the only configuration the phone needs.
- The Lambda is `<10 KB` of code, ~200 ms cold start on Graviton.
- `lambda/index.mjs` has no third-party deps — `@aws-sdk/*` ships with
  the Lambda runtime, so the deploy uploads a single file.
- IAM is scoped: the Lambda role can `PutItem` *only* into the audit
  table; nothing else.
- Source code is Apache-2.0 (matches the rest of the project), no
  proprietary AWS extensions used (works on LocalStack too).
