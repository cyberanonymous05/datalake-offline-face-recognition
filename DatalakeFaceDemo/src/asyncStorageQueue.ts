/**
 * AsyncStorage-backed AuditQueueBackend for the RN demo. Persistent across
 * app restarts, idempotent on eventId, FIFO by timestamp, capped. Events
 * carry no PII/biometrics (see src/sync.ts), so plaintext-at-rest is fine.
 */
import AsyncStorage from '@react-native-async-storage/async-storage';
import type { AuditEvent, AuditQueueBackend } from '@nhai/datalake-face';

const DEFAULT_KEY = 'dlf.audit.queue.v2';
const DEFAULT_CAP = 10_000;

export class AsyncStorageAuditQueue implements AuditQueueBackend {
  constructor(
    private readonly key: string = DEFAULT_KEY,
    private readonly cap: number = DEFAULT_CAP,
  ) {}

  private async read(): Promise<AuditEvent[]> {
    const raw = await AsyncStorage.getItem(this.key);
    if (!raw) return [];
    try { return JSON.parse(raw) as AuditEvent[]; } catch { return []; }
  }
  private async write(q: AuditEvent[]): Promise<void> {
    await AsyncStorage.setItem(this.key, JSON.stringify(q));
  }

  async enqueue(event: AuditEvent): Promise<void> {
    const q = await this.read();
    if (q.some((e) => e.eventId === event.eventId)) return;     // idempotent
    q.push(event);
    q.sort((a, b) => a.timestampMs - b.timestampMs);            // FIFO by ts
    while (q.length > this.cap) q.shift();                      // drop oldest over cap
    await this.write(q);
  }
  async drain(batchSize: number): Promise<AuditEvent[]> {
    return (await this.read()).slice(0, batchSize);             // non-destructive
  }
  async purge(eventIds: string[]): Promise<void> {
    if (eventIds.length === 0) return;
    const s = new Set(eventIds);
    await this.write((await this.read()).filter((e) => !s.has(e.eventId)));
  }
  async size(): Promise<number> { return (await this.read()).length; }

  /** Demo-only: wipe the whole queue (used by "Wipe local data"). */
  async clear(): Promise<void> { await AsyncStorage.removeItem(this.key); }
}
