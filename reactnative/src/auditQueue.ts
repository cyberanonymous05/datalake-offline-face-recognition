/**
 * Storage backend for the offline audit queue. The SyncEngine drains /
 * purges through this interface, so the same engine runs on top of the
 * encrypted native queue (full build) or any host-supplied store
 * (e.g. AsyncStorage in the RN demo). drain() must be NON-destructive —
 * removal happens only via purge(), only after a durable server 2xx.
 */
import type { AuditEvent } from './types';

export interface AuditQueueBackend {
  /** Idempotent on eventId. */
  enqueue(event: AuditEvent): Promise<void>;
  /** Up to batchSize oldest events. Does NOT remove them. */
  drain(batchSize: number): Promise<AuditEvent[]>;
  /** Remove the given eventIds. */
  purge(eventIds: string[]): Promise<void>;
  /** Number of queued events. */
  size(): Promise<number>;
}

/**
 * Backend wrapping the encrypted native queue (DatalakeFace.*). This is
 * the default backend in full builds. Imported lazily by SyncEngine so
 * that importing the engine never forces native-module resolution.
 */
export class NativeAuditQueue implements AuditQueueBackend {
  // Lazy import avoids a hard module-load dependency in test/host contexts
  // that pass their own backend.
  private get RN() {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    return require('./index').DatalakeFace as typeof import('./index').DatalakeFace;
  }
  enqueue(event: AuditEvent): Promise<void> { return this.RN.enqueueAuditEvent(event); }
  drain(batchSize: number): Promise<AuditEvent[]> { return this.RN.drainAuditQueue(batchSize); }
  purge(eventIds: string[]): Promise<void> { return this.RN.purgeAuditEntries(eventIds); }
  // No native size(); drain is non-destructive, so a large drain's length
  // is the queue size. Queues are tiny (UUID-sized rows), so this is cheap.
  async size(): Promise<number> { return (await this.RN.drainAuditQueue(1_000_000)).length; }
}
