/**
 * TurboModule spec (Codegen will generate the C++ glue from this).
 *
 * On a New Architecture (RN >= 0.72) build, this becomes a synchronous
 * JSI-backed module. On the legacy bridge, the same shape is exposed
 * via `NativeModules.DatalakeFace`. The `src/index.ts` facade hides
 * both paths.
 *
 * All methods take/return plain JSON serializable values. Frames are
 * passed as base64-encoded BGR bytes plus width/height — the host
 * camera pipeline (react-native-vision-camera) hands these in.
 */

import type { TurboModule } from 'react-native';
import { TurboModuleRegistry } from 'react-native';

export interface Spec extends TurboModule {
  initialize(serverPubKeyBase64: string, modelDir: string | null,
             appHome: string | null, logLevel: string): Promise<void>;

  deviceId(): Promise<string>;        // hex
  devicePubKey(): Promise<string>;    // base64

  enroll(framesJson: string): Promise<string>;          // returns Template JSON
  verify(referenceJson: string, framesJson: string,
         policy: string): Promise<string>;              // VerifyResult JSON
  identify(bundleBase64: string, siteId: string,
           framesJson: string, policy: string): Promise<string>;
  livenessOnly(framesJson: string, mode: string): Promise<string>;

  ingestBundle(bundleBase64: string, siteId: string): Promise<void>;
  purge(subjectId: string): Promise<void>;

  getDataInventory(): Promise<string>;
  getSecurityJournal(consume: boolean): Promise<string>;

  // Sync + purge — defined in syncEngine.ts but the native side owns
  // the durable queue. The JS facade calls `flushAuditQueue` when it
  // observes network restored.
  enqueueAuditEvent(payloadJson: string): Promise<void>;
  drainAuditQueue(batchSize: number): Promise<string>;   // JSON array
  purgeAuditEntries(idsJson: string): Promise<void>;
  // 112*112*3 BGR aligned-crop bytes -> 512 L2-normalized floats.
  embedAligned(bgr112: number[]): Promise<number[]>;
  // Median ms of `iters` native recognizer inferences (no bridge cost).
  benchmarkEmbed(iters: number): Promise<number>;
  // Full pipeline from a captured photo (file path): detect+align+embed.
  enrollFromImage(path: string, name: string): Promise<boolean>;
  identifyFromImage(path: string): Promise<string>; // JSON {match,name,score,second}
  // Single-frame liveness probe: JSON {face,x,y,w,h,yaw,smile,iod}.
  probe(path: string): Promise<string>;
}

export default TurboModuleRegistry.getEnforcing<Spec>('DatalakeFace');
