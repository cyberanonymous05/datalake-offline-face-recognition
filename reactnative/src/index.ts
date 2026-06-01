/**
 * @nhai/datalake-face — React Native facade for the Datalake 3.0 offline
 * face recognition + liveness SDK.
 *
 * This file is the entire JS API surface. The native side (Kotlin on
 * Android, Swift+ObjC++ on iOS) handles all model inference, crypto,
 * and the encrypted store via the shared C++ core under `cpp/`.
 */

import { NativeModules, Platform } from 'react-native';
// Value import (not `import type`): `T.FaceException` is constructed at
// runtime in invoke()'s error path, so T must be a real binding.
import * as T from './types';
export * from './types';

// Resolve TurboModule on new-architecture builds; fall back to the
// legacy NativeModules registry on older RN versions.
function resolveNative(): any {
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    return require('./NativeDatalakeFace').default;
  } catch {
    const fallback = NativeModules.DatalakeFace;
    if (!fallback) {
      const platform = Platform.OS;
      throw new Error(
        `[@nhai/datalake-face] native module not linked on ${platform}. ` +
        `Did you rebuild after installing?`,
      );
    }
    return fallback;
  }
}

const RN = resolveNative();

function severityOf(c: T.ReasonCode): T.Severity {
  switch (c) {
    case 'BUNDLE_EXPIRED':
    case 'BUNDLE_SIGNATURE_INVALID':
    case 'BUNDLE_DEVICE_MISMATCH':
    case 'BUNDLE_REPLAY':
      return 'security';
    case 'PAD_FAIL':
    case 'LOW_SIMILARITY':
    case 'AMBIGUOUS_MATCH':
    case 'MODEL_LOAD_FAILED':
      return 'fatal';
    case 'STALE_GALLERY':
    case 'RUNTIME_DELEGATE_DRIFT':
      return 'warning';
    case 'PAD_BORDERLINE_ESCALATED':
    case 'OK':
      return 'informational';
    default:
      return 'retryable';
  }
}

async function invoke<R>(fn: () => Promise<unknown>): Promise<R> {
  try {
    return (await fn()) as R;
  } catch (e: any) {
    const code = (e?.code ?? 'MODEL_LOAD_FAILED') as T.ReasonCode;
    throw new T.FaceException(code, severityOf(code),
      e?.message ?? String(e));
  }
}

function parseJSON<X>(s: string): X {
  return JSON.parse(s) as X;
}

export const DatalakeFace = {
  async initialize(opts: {
    serverPubKey: Uint8Array;
    modelDir?: string;
    appHome?: string;
    logLevel?: 'debug' | 'info' | 'warn' | 'error';
  }): Promise<void> {
    if (opts.serverPubKey.byteLength !== 32) {
      throw new Error('serverPubKey must be 32 bytes (Ed25519 public)');
    }
    const b64 = btoaUint8(opts.serverPubKey);
    await invoke<void>(() =>
      RN.initialize(b64, opts.modelDir ?? null, opts.appHome ?? null,
                    opts.logLevel ?? 'warn'),
    );
  },

  async deviceId(): Promise<string> { return invoke(() => RN.deviceId()); },
  async devicePubKey(): Promise<string> { return invoke(() => RN.devicePubKey()); },

  async enroll(frames: T.FaceFrame[]): Promise<T.Template> {
    const json = await invoke<string>(() =>
      RN.enroll(JSON.stringify(frames)),
    );
    return parseJSON<T.Template>(json);
  },

  async verify(args: {
    reference: T.Template;
    frames: T.FaceFrame[];
    policy?: T.VerifyPolicy;
  }): Promise<T.VerifyResult> {
    const json = await invoke<string>(() =>
      RN.verify(JSON.stringify(args.reference),
                JSON.stringify(args.frames),
                args.policy ?? 'standard'),
    );
    return parseJSON<T.VerifyResult>(json);
  },

  async identify(args: {
    bundle: Uint8Array;
    siteId: string;
    frames: T.FaceFrame[];
    policy?: T.IdentifyPolicy;
  }): Promise<T.IdentifyResult> {
    const json = await invoke<string>(() =>
      RN.identify(btoaUint8(args.bundle), args.siteId,
                  JSON.stringify(args.frames),
                  args.policy ?? 'standard'),
    );
    return parseJSON<T.IdentifyResult>(json);
  },

  async livenessOnly(args: {
    frames: T.FaceFrame[];
    mode?: T.LivenessMode;
  }): Promise<T.LivenessResult> {
    const json = await invoke<string>(() =>
      RN.livenessOnly(JSON.stringify(args.frames), args.mode ?? 'hybrid'),
    );
    return parseJSON<T.LivenessResult>(json);
  },

  async ingestBundle(bundle: Uint8Array, siteId: string): Promise<void> {
    await invoke(() => RN.ingestBundle(btoaUint8(bundle), siteId));
  },

  async purge(subjectId: string): Promise<void> {
    await invoke(() => RN.purge(subjectId));
  },

  async getDataInventory(): Promise<T.DataInventory> {
    const json = await invoke<string>(() => RN.getDataInventory());
    return parseJSON<T.DataInventory>(json);
  },

  async getSecurityJournal(consume = false): Promise<T.SecurityEvent[]> {
    const json = await invoke<string>(() => RN.getSecurityJournal(consume));
    return parseJSON<T.SecurityEvent[]>(json);
  },

  // ───── Audit queue (used by SyncEngine) ─────

  async enqueueAuditEvent(e: T.AuditEvent): Promise<void> {
    await invoke(() => RN.enqueueAuditEvent(JSON.stringify(e)));
  },

  async drainAuditQueue(batchSize = 50): Promise<T.AuditEvent[]> {
    const json = await invoke<string>(() => RN.drainAuditQueue(batchSize));
    return parseJSON<T.AuditEvent[]>(json);
  },

  async purgeAuditEntries(ids: string[]): Promise<void> {
    await invoke(() => RN.purgeAuditEntries(JSON.stringify(ids)));
  },

  /** Embed a 112x112 aligned BGR crop (37632 bytes, row-major) into a
   *  512-d L2-normalized embedding. The host's vision-camera frame
   *  processor produces the aligned crop (detect + 5-pt align); this
   *  runs the ONNX recognizer on it. Verified cosine 1.0 vs the Python
   *  reference (cpp/test/recognizer_test.cpp). */
  async embedAligned(crop: Uint8Array): Promise<Float32Array> {
    if (crop.length !== 112 * 112 * 3) {
      throw new Error(`embedAligned expects ${112 * 112 * 3} BGR bytes, got ${crop.length}`);
    }
    const out = await invoke<number[]>(() => RN.embedAligned(Array.from(crop)));
    return Float32Array.from(out);
  },

  /** True on-device recognizer latency: median milliseconds over `iters`
   *  native inferences (excludes the JS-bridge marshalling cost that a
   *  per-call embedAligned would include). */
  async benchmarkEmbed(iters = 50): Promise<number> {
    return invoke<number>(() => RN.benchmarkEmbed(iters));
  },

  /** Enrol a person from a captured photo file (detect+align+embed, pooled). */
  async enrollFromImage(path: string, name: string): Promise<boolean> {
    return invoke<boolean>(() => RN.enrollFromImage(path, name));
  },

  /** Identify the face in a captured photo against the enrolled gallery. */
  async identifyFromImage(path: string): Promise<{
    match: boolean; name: string; score: number; second: number;
  }> {
    const json = await invoke<string>(() => RN.identifyFromImage(path));
    return parseJSON(json);
  },

  /** Single-frame liveness probe — head-pose + smile from YuNet landmarks
   *  at no extra inference cost. The active challenge is the DELTA
   *  between two probes (look straight → turn or smile); a still photo
   *  produces ~zero delta and is rejected. */
  async probe(path: string): Promise<{
    face: boolean; x: number; y: number; w: number; h: number;
    yaw: number; smile: number; iod: number;
  }> {
    const json = await invoke<string>(() => RN.probe(path));
    return parseJSON(json);
  },
};

// btoa-like for Uint8 → base64 in RN (where global.btoa may not exist).
function btoaUint8(u: Uint8Array): string {
  if (typeof globalThis.btoa === 'function') {
    let s = '';
    for (let i = 0; i < u.length; i++) s += String.fromCharCode(u[i]);
    return globalThis.btoa(s);
  }
  // RN 0.71+ has Buffer polyfill via "buffer"; this path stays JS-only.
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { Buffer } = require('buffer');
  return Buffer.from(u).toString('base64');
}

export { SyncEngine, HttpsUploader, PermanentUploadError } from './syncEngine';
export type { Uploader, SyncEngineOptions, CycleInfo } from './syncEngine';
export { NativeAuditQueue } from './auditQueue';
export type { AuditQueueBackend } from './auditQueue';
export default DatalakeFace;
