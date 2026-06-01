# Integrating `@nhai/datalake-face` into Datalake 3.0 (React Native)

This guide drops the offline face-recognition + liveness SDK into an
existing React Native app (Android + iOS). Every symbol/path below is
real — see `reactnative/src/index.ts`, `reactnative/datalake-face.podspec`,
and the working example in `DatalakeFaceDemo/`.

## 1. Overview

`@nhai/datalake-face` is a React Native **native module**: a JS facade over
a shared C++ core (ONNX Runtime) with Kotlin (Android) and Swift + Obj-C++
(iOS) bridges. It does detection → 5-point alignment → 512-d embedding →
match, plus an active liveness challenge — **fully offline**. An optional
offline→online **audit sync/purge** layer ships alongside.

- Recognizer: 512-d FP16 MobileFaceNet, **6.5 MB** (YuNet detector +227 KB → ~6.7 MB total, well under the 20 MB budget).
- Latency: **p95 ≈ 19.5 ms / max 20.4 ms** per auth (single CPU core, 5000-subject gallery — `eval/reports/e2e_latency.json`); **≈ 31 ms/face** measured on a real mid-range Vivo V2041; Snapdragon-680 p95 projection ≈ 117 ms. All ≪ 1 s.
- OS: Android 8.0+ / iOS 12+.

## 2. Install

In the host app's `package.json` (the demo links it as a local path; a real
app would use a registry or git dependency):

```jsonc
"dependencies": {
  "@nhai/datalake-face": "file:../reactnative",        // or git/registry
  "react-native-image-picker": "^8.2.1",               // camera capture
  "@react-native-async-storage/async-storage": "^1.24.0", // sync queue (demo backend)
  "@react-native-community/netinfo": "^11.4.1"            // offline→online trigger
}
```

The SDK's `package.json` sets `"react-native": "src/index.ts"` / `"source":
"src/index.ts"`, so Metro consumes the TypeScript source directly.

## 3. Native linking

- **Android:** RN ≥ 0.71 autolinks via the package's `android/build.gradle`. No manual edits; the C++ core builds through the package's CMake.
- **iOS:** `cd ios && pod install` — `datalake-face.podspec` auto-links the Swift/Obj-C++ bridge + the C++ sources. Use the generated **`.xcworkspace`** (not `.xcodeproj`).
- The facade (`src/index.ts → resolveNative()`) resolves the TurboModule on New-Architecture builds and falls back to the legacy `NativeModules` registry on older RN — no host change needed either way.

(Full device walkthrough: `DatalakeFaceDemo/ios/HOW_TO_RUN_ON_IPHONE.md`.)

## 4. Bundling the models

Ship the two ONNX files from `models/`:

| File | Size | Role |
|---|---|---|
| `mobilefacenet.onnx` | 6.5 MB | 512-d recognizer (FP16) |
| `face_detection_yunet_2023mar.onnx` | 227 KB | detector + 5-pt landmarks |

- **Android:** place them in the app's external files dir and pass that path as `modelDir`. The demo uses `/storage/emulated/0/Android/data/<applicationId>/files` (see `App.tsx: MODEL_DIR`). App assets also work.
- **iOS:** add both files to the Xcode target's **Copy Bundle Resources** (blue folder reference); the SDK loads them from the bundle. Leave `modelDir` undefined on iOS.

## 5. JS API (`import { DatalakeFace } from '@nhai/datalake-face'`)

All methods are async. Signatures are from `reactnative/src/index.ts`.

| Method | Purpose |
|---|---|
| `initialize({ serverPubKey: Uint8Array(32), modelDir?, appHome?, logLevel? })` | Load detector + recognizer. `serverPubKey` is the 32-byte Ed25519 bundle-signing key. |
| `enrollFromImage(path: string, name: string): Promise<boolean>` | Detect+align+embed a captured photo into the gallery (demo enrolment). |
| `identifyFromImage(path: string): Promise<{match,name,score,second}>` | 1:N identify against the gallery. |
| `probe(path: string): Promise<{face,x,y,w,h,yaw,smile,iod}>` | Single-frame landmarks for the active liveness challenge. |
| `benchmarkEmbed(iters: number): Promise<number>` | Median native recognizer latency (ms). |
| `enroll / verify / identify / livenessOnly` | Frame-array DTO API for the production capture pipeline. |
| `ingestBundle(bundle, siteId)` · `purge(subjectId)` · `getDataInventory()` · `getSecurityJournal(consume)` | Signed-gallery ingest, biometric purge, on-device data inventory, tamper journal. |
| `enqueueAuditEvent(e)` · `drainAuditQueue(n)` · `purgeAuditEntries(ids)` | Encrypted audit queue (full build). |

Typical capture flow (mirrors `DatalakeFaceDemo/App.tsx`): `initialize` → take
photo via `launchCamera` → `probe` baseline → prompt turn/smile → `probe`
challenge (gate on Δyaw/Δsmile) → on pass, `identifyFromImage`.

## 6. Offline → online sync & purge

The SDK exports a backend-agnostic engine (`reactnative/src/syncEngine.ts`,
`auditQueue.ts`):

```ts
import { SyncEngine, HttpsUploader } from '@nhai/datalake-face';
import type { AuditQueueBackend, CycleInfo } from '@nhai/datalake-face';
```

- `SyncEngine` runs drain → upload → **purge only after a durable 2xx**, with idempotent retry (server dedupes on `eventId`), exponential backoff, and 4xx-drop.
- It takes a pluggable `AuditQueueBackend` (`enqueue/drain/purge/size`). Default = `NativeAuditQueue` (the AES-256-GCM encrypted SQLite queue, full build). The demo supplies an **AsyncStorage** backend (`DatalakeFaceDemo/src/asyncStorageQueue.ts`) because the native encrypted queue isn't compiled into the minimal mobile build (§7).
- Events are **privacy-correct**: no name, no raw score — a pseudonymous `subjectRef` + a 0.05-quantized `score_q`. See `DatalakeFaceDemo/src/sync.ts` for the full wiring (NetInfo trigger, device id, `enqueueEnroll`/`enqueueIdentify`/`syncNow`/`inventory`/`wipeLocalData`).
- Server: deploy `aws/` (HTTP API → Lambda → DynamoDB, idempotent on `eventId`) or run the local mock `aws/local-server.mjs`; set the endpoint in `config.ts`.

Contracts: [`aws-sync-contract.md`](docs/superpowers/specs/2026-05-26-v1.2-aws-sync-contract.md),
[`reliability design`](docs/superpowers/specs/2026-05-28-v1.2-sync-purge-reliability-design.md).

## 7. Build flavors (`DLF_MOBILE_MINIMAL`)

- **Minimal build (the demo):** podspec sets `DLF_WITH_ONNX=1 DLF_ORT_COREML=1 DLF_MOBILE_MINIMAL=1`. The ONNX recognizer/pipeline are in; **libsodium/OpenSSL/SQLite — and therefore the native encrypted store, signed-bundle crypto, and native audit queue — are compiled out**. This keeps the binary lean and is why the demo uses the JS AsyncStorage sync backend. `purge()`/`getDataInventory()` are bridge stubs in this build.
- **Full build:** drop `DLF_MOBILE_MINIMAL` (links the crypto deps) to get the encrypted store + native audit queue. Tested in the Python reference + the desktop C++ build (cross-language bundle interop verified Go ↔ Python ↔ C++).

Match the flavor to your security requirements; the JS API surface is identical either way.

## 8. Performance & footprint (measured)

| Metric | Value | Source |
|---|---|---|
| Recognizer + detector size | 6.7 MB (≤ 20 MB budget) | `scripts/audit_size.py` |
| Per-auth latency (dev, single core) | p95 19.5 ms / max 20.4 ms | `eval/reports/e2e_latency.json` |
| Real mid-range device | ≈ 31 ms/face (Vivo V2041) | on-device run |
| Snapdragon-680 projection | ≈ 117 ms p95 | conservative CPU-only scaling |
| LFW accuracy / EER | 98.72% / 1.70% | `eval/reports/far_sweep.json` |

All inference is CPU-only (no GPU required); CoreML/NNAPI delegates are wired for further speedups on supported devices.
