/**
 * SyncEngine — offline-first audit queue → AWS push → local purge.
 *
 * The engine runs against a pluggable AuditQueueBackend (see auditQueue.ts):
 *   - drain (non-destructive) -> upload -> purge ONLY on durable 2xx.
 *   - 5xx / network errors leave events queued and retry with backoff.
 *   - 4xx (PermanentUploadError) drops the malformed batch so it can't loop.
 * Crash between upload-success and purge is safe: the next cycle re-uploads
 * and the server dedupes on eventId.
 */
import { AppState } from 'react-native';
import type { AuditEvent } from './types';
import type { AuditQueueBackend } from './auditQueue';

export interface Uploader {
  /** Push a batch. Treat eventId as the idempotency key. Throw on transient
   *  errors (engine retries); throw PermanentUploadError on permanently
   *  malformed input (engine drops). Return only on durable commit. */
  pushBatch(batch: AuditEvent[]): Promise<void>;
}

export interface CycleInfo {
  drained: number;
  uploaded: number;
  dropped: number;
  /** Best-effort queue size after the cycle. Omitted on no-op/cheap paths
   *  to avoid an O(queue) backend size() call (the native queue has no
   *  cheap count). */
  remaining?: number;
}

export interface SyncEngineOptions {
  uploader: Uploader;
  /** Storage backend. Defaults (lazily) to the native encrypted queue. */
  queue?: AuditQueueBackend;
  batchSize?: number;
  maxBackoffMs?: number;
  onCycle?: (info: CycleInfo) => void;
  /** Engine only runs a cycle when this returns true. Wire to NetInfo. */
  isOnline?: () => Promise<boolean>;
}

const DEFAULT_BATCH = 50;
const DEFAULT_MAX_BACKOFF_MS = 5 * 60 * 1000;

/** 4xx-class error — retrying won't help; the engine drops these events. */
export class PermanentUploadError extends Error {}

export class SyncEngine {
  private running = false;
  private cycleInFlight = false;
  private backoffMs = 1000;
  private appStateSub: { remove(): void } | null = null;
  private readonly queue: AuditQueueBackend;

  constructor(private readonly opts: SyncEngineOptions) {
    this.queue = opts.queue ?? makeNativeQueue();
  }

  async start(): Promise<void> {
    if (this.running) return;
    this.running = true;
    this.appStateSub = AppState.addEventListener('change', (state) => {
      if (state === 'active') void this.kick();
    });
    void this.kick();
  }

  async stop(): Promise<void> {
    this.running = false;
    this.appStateSub?.remove();
    this.appStateSub = null;
  }

  /** Fire-and-forget cycle for triggers (foreground, NetInfo). */
  async kick(): Promise<void> {
    if (!this.running || this.cycleInFlight) return;
    await this.runOnce();
  }

  /** Awaitable single cycle. Used by the manual "Sync" button and tests. */
  async runOnce(): Promise<CycleInfo> {
    if (this.cycleInFlight) {
      return { drained: 0, uploaded: 0, dropped: 0 };
    }
    this.cycleInFlight = true;
    try {
      if (this.opts.isOnline && !(await this.opts.isOnline())) {
        this.scheduleRetry(false);
        const info: CycleInfo = { drained: 0, uploaded: 0, dropped: 0 };
        this.opts.onCycle?.(info);
        return info;
      }
      const batchSize = this.opts.batchSize ?? DEFAULT_BATCH;
      const batch = await this.queue.drain(batchSize);
      if (batch.length === 0) {
        this.backoffMs = 1000;
        const info = { drained: 0, uploaded: 0, dropped: 0, remaining: 0 };
        this.opts.onCycle?.(info);
        return info;
      }
      const ids = batch.map((e) => e.eventId);
      try {
        await this.opts.uploader.pushBatch(batch);
      } catch (err) {
        if (err instanceof PermanentUploadError) {
          await this.queue.purge(ids);            // drop malformed; never loop
          this.backoffMs = 1000;
          const info: CycleInfo = { drained: batch.length, uploaded: 0, dropped: batch.length };
          this.opts.onCycle?.(info);
          return info;
        }
        this.scheduleRetry(true);                  // transient: keep queued, back off
        const info: CycleInfo = { drained: batch.length, uploaded: 0, dropped: 0 };
        this.opts.onCycle?.(info);
        return info;
      }
      await this.queue.purge(ids);                 // durable success only
      this.backoffMs = 1000;
      // A partial batch means the whole queue was drained -> nothing remains,
      // so report 0 without a (possibly O(queue)) size() call. Only a full
      // batch might leave more, so check size() then and chain another cycle.
      const remaining = batch.length < batchSize ? 0 : await this.queue.size();
      const info: CycleInfo = { drained: batch.length, uploaded: batch.length, dropped: 0, remaining };
      this.opts.onCycle?.(info);
      if (remaining > 0) setTimeout(() => void this.kick(), 50);
      return info;
    } finally {
      this.cycleInFlight = false;
    }
  }

  private scheduleRetry(increment: boolean): void {
    if (!this.running) return;
    const delay = this.backoffMs;
    if (increment) {
      this.backoffMs = Math.min(this.backoffMs * 2, this.opts.maxBackoffMs ?? DEFAULT_MAX_BACKOFF_MS);
    }
    setTimeout(() => void this.kick(), delay);
  }
}

function makeNativeQueue(): AuditQueueBackend {
  // Lazy require: importing SyncEngine must not force native resolution.
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { NativeAuditQueue } = require('./auditQueue');
  return new NativeAuditQueue();
}

/**
 * Reference uploader: POST {events:[...]} to an HTTPS endpoint (AWS HTTP API
 * / Lambda URL / local mock). 2xx → commit; 4xx → PermanentUploadError;
 * 5xx/network → throw (retry).
 */
export class HttpsUploader implements Uploader {
  constructor(
    private readonly endpoint: string,
    private readonly opts: { headers?: Record<string, string>; timeoutMs?: number } = {},
  ) {}

  async pushBatch(batch: AuditEvent[]): Promise<void> {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), this.opts.timeoutMs ?? 30000);
    try {
      const r = await fetch(this.endpoint, {
        method: 'POST',
        headers: { 'content-type': 'application/json', ...(this.opts.headers ?? {}) },
        body: JSON.stringify({ events: batch }),
        signal: ctrl.signal,
      });
      if (r.status >= 200 && r.status < 300) return;
      if (r.status >= 400 && r.status < 500) {
        throw new PermanentUploadError(`uploader: ${r.status} (client error)`);
      }
      throw new Error(`uploader: ${r.status}`);
    } finally {
      clearTimeout(t);
    }
  }
}
