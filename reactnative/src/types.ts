/** Public DTOs. Mirror src/datalake_face/types.py and cpp types.h. */

export type LivenessMode = 'passive' | 'active' | 'hybrid';
export type VerifyPolicy = 'standard' | 'strict' | 'loose';
export type IdentifyPolicy = 'standard' | 'strict' | 'loose';
export type Severity =
  | 'retryable'
  | 'informational'
  | 'warning'
  | 'fatal'
  | 'security';

export type ReasonCode =
  | 'NO_FACE' | 'MULTIPLE_FACES' | 'FACE_TOO_SMALL' | 'OFF_CENTER'
  | 'EXTREME_POSE' | 'LOW_LIGHT' | 'OVEREXPOSED' | 'BLURRY'
  | 'PAD_BORDERLINE_ESCALATED' | 'PAD_FAIL'
  | 'LOW_SIMILARITY' | 'AMBIGUOUS_MATCH'
  | 'STALE_GALLERY' | 'BUNDLE_EXPIRED' | 'BUNDLE_SIGNATURE_INVALID'
  | 'BUNDLE_DEVICE_MISMATCH' | 'BUNDLE_REPLAY'
  | 'MODEL_LOAD_FAILED' | 'RUNTIME_DELEGATE_DRIFT' | 'OK';

/** A camera frame. `pixelsBase64` is BGR uint8, row-major, length = w*h*3. */
export interface FaceFrame {
  pixelsBase64: string;
  width: number;
  height: number;
  timestampMs?: number;
  rotation?: 0 | 90 | 180 | 270;
}

export interface Template {
  embeddingBase64: string;   // 512 float32 little-endian
  qualityScore: number;
  sdkVersion: string;
  modelVersion: number;
  captureMeta?: Record<string, unknown>;
}

export interface VerifyResult {
  match: boolean;
  score: number;
  livenessMode: LivenessMode;
  livenessScore: number;
  qualityScore: number;
  reasonCodes: ReasonCode[];
}

export interface IdentifyHit {
  subjectId: string;
  score: number;
}

export interface IdentifyResult {
  match: boolean;
  topK: IdentifyHit[];
  livenessMode: LivenessMode;
  livenessScore: number;
  qualityScore: number;
  reasonCodes: ReasonCode[];
}

export interface LivenessResult {
  real: boolean;
  score: number;
  mode: LivenessMode;
  reasonCodes: ReasonCode[];
}

export interface DataInventory {
  cachedBundles: number;
  subjectsCached: number;
  tamperJournalEvents: number;
  storageBytes: number;
  oldestBundleIssuedAt: number | null;
}

export interface SecurityEvent {
  timestampMs: number;
  code: ReasonCode;
  detail: string;
}

/** Audit event written to the offline queue for AWS sync. */
export interface AuditEvent {
  /** Stable per-event id; idempotency key on the server. */
  eventId: string;
  /** "enroll" | "verify" | "identify" | "liveness" | "security" */
  kind: string;
  /** Unix ms when the event was generated on device. */
  timestampMs: number;
  /** site / subject / device context. No PII / biometrics. */
  context: Record<string, unknown>;
  /** Outcome summary — never includes embeddings or raw images. */
  outcome: Record<string, unknown>;
}

export class FaceException extends Error {
  constructor(
    public readonly code: ReasonCode,
    public readonly severity: Severity,
    message: string,
  ) {
    super(`[${code}/${severity}] ${message}`);
  }
}
