/**
 * Datalake 3.0 — audit-event receiver.
 *
 * Wire-format contract (must match DatalakeFaceDemo/SyncQueue.ts):
 *   POST /events
 *   Content-Type: application/json
 *   Body: { events: AuditEvent[] }
 *   AuditEvent: {
 *     eventId:    string,          // client-generated, used as the
 *                                  // dedupe / idempotency key
 *     kind:       'enroll' | 'identify' | 'liveness',
 *     timestampMs: number,
 *     context:    object,
 *     outcome:    object,
 *   }
 *
 * Response:
 *   200 { accepted: number, deduped: number }   on success
 *   400 { error: string }                       on bad input
 *
 * Why DynamoDB and not S3 (asked frequently): idempotent writes
 * via `ConditionExpression: attribute_not_exists(eventId)` give
 * us free dedupe on client retries. S3 would need a separate
 * compaction job to dedupe. DynamoDB row size is well under the
 * 400 KB item cap — events are a few hundred bytes each.
 *
 * Runs on Lambda Node.js 20+; @aws-sdk/* is in the runtime so the
 * deployment artefact is just this file (no node_modules to upload).
 */

import {
  DynamoDBClient,
} from '@aws-sdk/client-dynamodb';
import {
  DynamoDBDocumentClient,
  PutCommand,
} from '@aws-sdk/lib-dynamodb';

const REGION = process.env.AWS_REGION || 'ap-south-1';   // Mumbai by default
const TABLE  = process.env.TABLE_NAME || 'DatalakeAuditEvents';
// Reject obvious abuse / mis-pointed clients early — real batches
// are < 50 KB even at the 50-event limit.
const MAX_BODY_BYTES = 1_000_000;
const MAX_EVENTS     = 500;

const ddb = DynamoDBDocumentClient.from(
  new DynamoDBClient({ region: REGION }),
  { marshallOptions: { removeUndefinedValues: true } },
);

function ok(body) {
  return {
    statusCode: 200,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  };
}

function bad(status, message) {
  return {
    statusCode: status,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ error: message }),
  };
}

function validateEvent(e) {
  if (!e || typeof e !== 'object')                 return 'event must be an object';
  if (typeof e.eventId !== 'string' || !e.eventId) return 'eventId must be a non-empty string';
  if (!['enroll', 'identify', 'liveness'].includes(e.kind))
                                                   return `kind must be one of enroll|identify|liveness`;
  if (typeof e.timestampMs !== 'number')           return 'timestampMs must be a number';
  if (e.context && typeof e.context !== 'object')  return 'context must be an object';
  if (e.outcome && typeof e.outcome !== 'object')  return 'outcome must be an object';
  return null;
}

export async function handler(event) {
  // Both API Gateway HTTP API and Function URL trigger shapes.
  const raw = event?.body
    ? (event.isBase64Encoded
        ? Buffer.from(event.body, 'base64').toString('utf8')
        : event.body)
    : null;
  if (!raw)                            return bad(400, 'empty body');
  if (raw.length > MAX_BODY_BYTES)     return bad(413, 'body too large');

  let parsed;
  try { parsed = JSON.parse(raw); }
  catch (e) { return bad(400, `invalid JSON: ${e.message}`); }

  const events = parsed?.events;
  if (!Array.isArray(events))          return bad(400, 'events must be an array');
  if (events.length === 0)             return ok({ accepted: 0, deduped: 0 });
  if (events.length > MAX_EVENTS)      return bad(413, `at most ${MAX_EVENTS} events per batch`);

  let accepted = 0, deduped = 0;
  for (const e of events) {
    const err = validateEvent(e);
    if (err) return bad(400, `event ${accepted + deduped}: ${err}`);

    try {
      await ddb.send(new PutCommand({
        TableName: TABLE,
        Item: {
          eventId:     e.eventId,
          kind:        e.kind,
          timestampMs: e.timestampMs,
          context:     e.context ?? {},
          outcome:     e.outcome ?? {},
          receivedAt:  Date.now(),
        },
        // Idempotency — silent dedupe on client retries.
        ConditionExpression: 'attribute_not_exists(eventId)',
      }));
      accepted += 1;
    } catch (e) {
      if (e?.name === 'ConditionalCheckFailedException') { deduped += 1; continue; }
      // Anything else is a real failure — bail out so the client retries
      // the whole batch (eventId dedupe keeps that safe).
      console.error('DDB put failed', e);
      return bad(500, `storage error after ${accepted} writes: ${e?.message ?? String(e)}`);
    }
  }
  return ok({ accepted, deduped });
}
