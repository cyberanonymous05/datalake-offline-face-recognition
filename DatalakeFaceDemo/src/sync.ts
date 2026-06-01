/**
 * Demo sync wiring: privacy-correct event builders + a SyncEngine running on
 * the AsyncStorage backend, with NetInfo + foreground triggers.
 *
 * Privacy: events NEVER contain a name or a raw score. The matched name
 * stays in the on-screen log only; the synced event carries a pseudonymous
 * subjectRef (FNV-1a) and a 0.05-quantized score_q. Matches the project's
 * AWS sync contract.
 */
import NetInfo from '@react-native-community/netinfo';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { SyncEngine, HttpsUploader } from '@nhai/datalake-face';
import type { AuditEvent, CycleInfo } from '@nhai/datalake-face';
import { AsyncStorageAuditQueue } from './asyncStorageQueue';
import { AWS_ENDPOINT, SITE_ID, SDK_VER, BATCH_SIZE } from '../config';

// ── pure helpers (unit-tested) ───────────────────────────────────────────

export function quantizeScore(s: number, step = 0.05): number {
  return Math.round(Math.round(s / step) * step * 1000) / 1000;
}

/** Non-cryptographic pseudonym. Demo-grade; production uses a keyed HMAC. */
export function fnv1a(s: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return (h >>> 0).toString(16).padStart(8, '0');
}

function newEventId(): string {
  return Array.from({ length: 16 }, () =>
    Math.floor(Math.random() * 256).toString(16).padStart(2, '0')).join('');
}

const DEVICE_ID_KEY = 'dlf.deviceId';
export async function getDeviceId(): Promise<string> {
  let id = await AsyncStorage.getItem(DEVICE_ID_KEY);
  if (!id) { id = newEventId(); await AsyncStorage.setItem(DEVICE_ID_KEY, id); }
  return id;
}

export async function buildEnrollEvent(name: string, ok: boolean): Promise<AuditEvent> {
  return {
    eventId: newEventId(), kind: 'enroll', timestampMs: Date.now(),
    context: { deviceId: await getDeviceId(), siteId: SITE_ID, sdkVer: SDK_VER,
               policy: 'standard', subjectRef: fnv1a(name) },
    outcome: { ok },
  };
}

export async function buildIdentifyEvent(p: {
  match: boolean; score: number; name: string; livenessVerified: boolean;
}): Promise<AuditEvent> {
  return {
    eventId: newEventId(), kind: 'identify', timestampMs: Date.now(),
    context: { deviceId: await getDeviceId(), siteId: SITE_ID, sdkVer: SDK_VER,
               policy: 'standard', livenessVerified: p.livenessVerified,
               ...(p.match && p.name ? { subjectRef: fnv1a(p.name) } : {}) },
    outcome: { match: p.match, score_q: quantizeScore(p.score),
               reasons: [p.match ? 'OK' : 'LOW_SIMILARITY'] },
  };
}

// ── engine wiring ──────────────────────────────────────────────────────────

const queue = new AsyncStorageAuditQueue();
const isOnline = async () => {
  const s = await NetInfo.fetch();
  return !!s.isConnected && s.isInternetReachable !== false;
};
let engine: SyncEngine | null = null;
let netUnsub: (() => void) | null = null;

/** Tear down the running engine + NetInfo listener (null-safe, idempotent). */
function teardown(): void {
  void engine?.stop();
  engine = null;
  netUnsub?.();
  netUnsub = null;
}

/** Start auto-sync (foreground + NetInfo offline→online). Returns unsubscribe.
 *  Idempotent: any prior engine/listener is torn down first, so a double
 *  invoke (React StrictMode / Fast Refresh) can't leak an engine or listener. */
export function startAutoSync(onCycle: (i: CycleInfo) => void): () => void {
  teardown();
  const e = new SyncEngine({
    queue, uploader: new HttpsUploader(AWS_ENDPOINT), batchSize: BATCH_SIZE, isOnline, onCycle,
  });
  engine = e;
  void e.start();
  let wasOnline: boolean | null = null;
  netUnsub = NetInfo.addEventListener((s) => {
    const online = !!s.isConnected && s.isInternetReachable !== false;
    if (online && wasOnline === false) void e.kick();   // target this engine, not module state
    wasOnline = online;
  });
  return teardown;
}

export async function enqueueEnroll(name: string, ok: boolean): Promise<void> {
  await queue.enqueue(await buildEnrollEvent(name, ok));
}
export async function enqueueIdentify(p: {
  match: boolean; score: number; name: string; livenessVerified: boolean;
}): Promise<void> {
  await queue.enqueue(await buildIdentifyEvent(p));
}

/** Manual "Sync to AWS" button. Forces one cycle and returns the result.
 *  If auto-sync isn't running, a one-shot engine is created — intentionally
 *  NOT start()-ed (manual-only; no background retry). */
export async function syncNow(): Promise<CycleInfo> {
  if (!engine) engine = new SyncEngine({
    queue, uploader: new HttpsUploader(AWS_ENDPOINT), batchSize: BATCH_SIZE, isOnline,
  });
  return engine.runOnce();
}

export async function pendingCount(): Promise<number> { return queue.size(); }

export interface Inventory { pending: number; deviceId: string; endpoint: string; }
export async function inventory(): Promise<Inventory> {
  return { pending: await queue.size(), deviceId: await getDeviceId(), endpoint: AWS_ENDPOINT };
}

/** Wipe the local audit queue (the gallery is dropped by re-init in App). */
export async function wipeLocalData(): Promise<void> { await queue.clear(); }
