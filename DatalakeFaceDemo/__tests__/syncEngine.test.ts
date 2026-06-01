import { SyncEngine, HttpsUploader, PermanentUploadError } from '@nhai/datalake-face';
import type { AuditEvent, AuditQueueBackend } from '@nhai/datalake-face';

function ev(id: string): AuditEvent {
  return { eventId: id, kind: 'identify', timestampMs: Date.now(), context: {}, outcome: {} };
}

// In-memory backend honoring the non-destructive drain contract.
class FakeQueue implements AuditQueueBackend {
  rows: AuditEvent[] = [];
  async enqueue(e: AuditEvent) { if (!this.rows.some(r => r.eventId === e.eventId)) this.rows.push(e); }
  async drain(n: number) { return this.rows.slice(0, n); }
  async purge(ids: string[]) { const s = new Set(ids); this.rows = this.rows.filter(r => !s.has(r.eventId)); }
  async size() { return this.rows.length; }
}

test('runOnce drains, uploads, then purges on success', async () => {
  const queue = new FakeQueue();
  await queue.enqueue(ev('a')); await queue.enqueue(ev('b'));
  const uploaded: AuditEvent[][] = [];
  const engine = new SyncEngine({
    queue,
    uploader: { pushBatch: async (b) => { uploaded.push(b); } },
    isOnline: async () => true,
  });
  const info = await engine.runOnce();
  expect(info).toEqual({ drained: 2, uploaded: 2, dropped: 0, remaining: 0 });
  expect(uploaded[0].map(e => e.eventId)).toEqual(['a', 'b']);
  expect(await queue.size()).toBe(0);
});

test('upload failure leaves the queue intact (retry later)', async () => {
  const queue = new FakeQueue();
  await queue.enqueue(ev('a'));
  const engine = new SyncEngine({
    queue,
    uploader: { pushBatch: async () => { throw new Error('5xx'); } },
    isOnline: async () => true,
  });
  const info = await engine.runOnce();
  expect(info.uploaded).toBe(0);
  expect(await queue.size()).toBe(1);
});

test('4xx (PermanentUploadError) drops the batch instead of looping', async () => {
  const queue = new FakeQueue();
  await queue.enqueue(ev('a'));
  const engine = new SyncEngine({
    queue,
    uploader: { pushBatch: async () => { throw new PermanentUploadError('uploader: 400'); } },
    isOnline: async () => true,
  });
  const info = await engine.runOnce();
  expect(info.dropped).toBe(1);
  expect(await queue.size()).toBe(0);
});

test('idempotent retry after a half-commit produces no duplicates server-side', async () => {
  const queue = new FakeQueue();
  await queue.enqueue(ev('a')); await queue.enqueue(ev('b'));
  const server = new Map<string, AuditEvent>();
  let firstCall = true;
  const uploader = {
    pushBatch: async (b: AuditEvent[]) => {
      for (const e of b) server.set(e.eventId, e);   // server commits (idempotent on id)
      if (firstCall) { firstCall = false; throw new Error('network dropped after commit'); }
    },
  };
  const engine = new SyncEngine({ queue, uploader, isOnline: async () => true });
  await engine.runOnce();                 // commits server-side but throws -> queue intact
  expect(await queue.size()).toBe(2);
  await engine.runOnce();                 // re-uploads; server dedupes; purge succeeds
  expect(server.size).toBe(2);            // no duplicates
  expect(await queue.size()).toBe(0);
});

test('offline skips the cycle', async () => {
  const queue = new FakeQueue();
  await queue.enqueue(ev('a'));
  const engine = new SyncEngine({
    queue,
    uploader: { pushBatch: async () => { throw new Error('should not be called'); } },
    isOnline: async () => false,
  });
  const info = await engine.runOnce();
  expect(info).toEqual({ drained: 0, uploaded: 0, dropped: 0 });
  expect(await queue.size()).toBe(1);   // backlog still queued (read separately)
});

test('HttpsUploader throws PermanentUploadError on 4xx, plain Error on 5xx', async () => {
  const g: any = global;
  g.fetch = jest.fn(async () => ({ status: 400 }));
  await expect(new HttpsUploader('http://x/events').pushBatch([ev('a')]))
    .rejects.toBeInstanceOf(PermanentUploadError);
  g.fetch = jest.fn(async () => ({ status: 500 }));
  await expect(new HttpsUploader('http://x/events').pushBatch([ev('a')]))
    .rejects.toThrow('uploader: 500');
  g.fetch = jest.fn(async () => ({ status: 200 }));
  await expect(new HttpsUploader('http://x/events').pushBatch([ev('a')])).resolves.toBeUndefined();
});
