/**
 * Local stand-in for the deployed Lambda/API Gateway. Same wire
 * contract; no AWS account, no DynamoDB. Useful for the recorded
 * demo + reviewers who want to run the full offline → online flow
 * without provisioning real AWS.
 *
 * Usage:
 *   node aws/local-server.mjs                       # listens on :3001
 *   PORT=4000 node aws/local-server.mjs             # custom port
 *
 * Then in DatalakeFaceDemo/App.tsx:
 *   AWS_ENDPOINT = 'http://<your-mac-ip>:3001/events'
 * Or on Android via adb:
 *   adb reverse tcp:3001 tcp:3001
 *   AWS_ENDPOINT = 'http://localhost:3001/events'
 *
 * Storage: a single in-memory Map. Restart clears it. The Map is
 * keyed by eventId so duplicate POSTs increment `deduped`, matching
 * the Lambda's DynamoDB ConditionExpression dedupe semantics.
 */

import http from 'node:http';

const PORT = Number(process.env.PORT || 3001);
const store = new Map();   // eventId -> { receivedAt, event }

function json(res, status, body) {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(body));
}

function badEvent(e) {
  if (!e || typeof e !== 'object')                 return 'event must be an object';
  if (typeof e.eventId !== 'string' || !e.eventId) return 'eventId must be a non-empty string';
  if (!['enroll', 'identify', 'liveness'].includes(e.kind))
                                                   return `kind must be one of enroll|identify|liveness`;
  if (typeof e.timestampMs !== 'number')           return 'timestampMs must be a number';
  return null;
}

const server = http.createServer((req, res) => {
  const t0 = Date.now();
  if (req.method === 'GET' && req.url === '/health') {
    return json(res, 200, { ok: true, stored: store.size });
  }
  if (req.method === 'GET' && req.url === '/events') {
    return json(res, 200, { count: store.size,
                            events: [...store.values()].map(v => v.event) });
  }
  if (!(req.method === 'POST' && req.url === '/events')) {
    return json(res, 404, { error: 'not found' });
  }

  let raw = '';
  req.setEncoding('utf8');
  req.on('data', (chunk) => { raw += chunk; if (raw.length > 1_000_000) req.destroy(); });
  req.on('end', () => {
    let parsed;
    try { parsed = JSON.parse(raw); }
    catch (e) { return json(res, 400, { error: `invalid JSON: ${e.message}` }); }
    const events = parsed?.events;
    if (!Array.isArray(events)) return json(res, 400, { error: 'events must be an array' });
    if (events.length > 500)    return json(res, 413, { error: 'at most 500 events per batch' });

    let accepted = 0, deduped = 0;
    for (const e of events) {
      const err = badEvent(e);
      if (err) return json(res, 400, { error: `event ${accepted + deduped}: ${err}` });
      if (store.has(e.eventId)) { deduped += 1; continue; }
      store.set(e.eventId, { receivedAt: Date.now(), event: e });
      accepted += 1;
    }
    const dt = Date.now() - t0;
    console.log(`[${new Date().toISOString()}] POST /events  ` +
                `accepted=${accepted} deduped=${deduped} total_stored=${store.size}  (${dt} ms)`);
    json(res, 200, { accepted, deduped });
  });
});

server.listen(PORT, () => {
  console.log(`[datalake mock] listening on http://0.0.0.0:${PORT}`);
  console.log(`  POST /events      receive audit batch`);
  console.log(`  GET  /events      list stored events`);
  console.log(`  GET  /health      { ok: true, stored: N }`);
});
