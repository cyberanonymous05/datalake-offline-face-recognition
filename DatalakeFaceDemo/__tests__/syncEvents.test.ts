import { quantizeScore, fnv1a, buildEnrollEvent, buildIdentifyEvent } from '../src/sync';

test('quantizeScore snaps to the 0.05 grid', () => {
  expect(quantizeScore(0.926)).toBe(0.95);
  expect(quantizeScore(0.53)).toBe(0.55);
  expect(quantizeScore(0.0)).toBe(0.0);
});

test('fnv1a is stable and hex', () => {
  expect(fnv1a('Adesh')).toBe(fnv1a('Adesh'));
  expect(fnv1a('Adesh')).toMatch(/^[0-9a-f]{8}$/);
  expect(fnv1a('Adesh')).not.toBe(fnv1a('Bilal'));
});

test('enroll event carries NO name and a subjectRef hash', async () => {
  const e = await buildEnrollEvent('Adesh', true);
  expect(e.kind).toBe('enroll');
  expect(JSON.stringify(e)).not.toContain('Adesh');     // no PII leak
  expect(e.context.subjectRef).toBe(fnv1a('Adesh'));
  expect(e.outcome.ok).toBe(true);
  expect(e.eventId).toMatch(/^[0-9a-f]{32}$/);
});

test('identify event has quantized score and no raw score / name', async () => {
  const e = await buildIdentifyEvent({ match: true, score: 0.926, name: 'Adesh', livenessVerified: true });
  expect(e.outcome.score_q).toBe(0.95);
  expect(e.outcome).not.toHaveProperty('score');         // raw score never stored
  expect(JSON.stringify(e)).not.toContain('Adesh');
  expect(e.context.livenessVerified).toBe(true);
});
