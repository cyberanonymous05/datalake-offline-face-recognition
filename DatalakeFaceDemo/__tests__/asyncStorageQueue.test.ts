import type { AuditEvent } from '@nhai/datalake-face';
import { AsyncStorageAuditQueue } from '../src/asyncStorageQueue';

function ev(id: string, ts: number): AuditEvent {
  return { eventId: id, kind: 'identify', timestampMs: ts, context: {}, outcome: {} };
}

test('enqueue is idempotent on eventId', async () => {
  const q = new AsyncStorageAuditQueue('test.key.1');
  await q.enqueue(ev('a', 1));
  await q.enqueue(ev('a', 1));
  expect(await q.size()).toBe(1);
});

test('drain returns oldest-first and does NOT remove', async () => {
  const q = new AsyncStorageAuditQueue('test.key.2');
  await q.enqueue(ev('b', 2));
  await q.enqueue(ev('a', 1));
  const batch = await q.drain(10);
  expect(batch.map(e => e.eventId)).toEqual(['a', 'b']);
  expect(await q.size()).toBe(2);          // non-destructive
});

test('purge removes only the named ids', async () => {
  const q = new AsyncStorageAuditQueue('test.key.3');
  await q.enqueue(ev('a', 1));
  await q.enqueue(ev('b', 2));
  await q.purge(['a']);
  expect((await q.drain(10)).map(e => e.eventId)).toEqual(['b']);
});

test('cap drops the oldest when exceeded', async () => {
  const q = new AsyncStorageAuditQueue('test.key.4', 2);
  await q.enqueue(ev('a', 1));
  await q.enqueue(ev('b', 2));
  await q.enqueue(ev('c', 3));
  expect((await q.drain(10)).map(e => e.eventId)).toEqual(['b', 'c']);
});

test('clear empties the queue', async () => {
  const q = new AsyncStorageAuditQueue('test.key.5');
  await q.enqueue(ev('a', 1));
  await q.clear();
  expect(await q.size()).toBe(0);
});
