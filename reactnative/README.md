# @nhai/datalake-face — React Native plugin

React Native facade for the Datalake 3.0 offline face recognition +
liveness SDK. Cross-platform (Android 8.0+ / iOS 12+). Wraps the
shared C++ core under `../cpp/` and the encrypted store, bundle
crypto, and AI pipeline declared in `../src/datalake_face/`.

## Install

```
yarn add @nhai/datalake-face react-native-vision-camera
cd ios && pod install
```

The plugin auto-links via React Native's package autolinking on
RN 0.71+. No manual `MainApplication.java` edits required.

## Quickstart

```ts
import {
  DatalakeFace,
  HttpsUploader,
  SyncEngine,
} from '@nhai/datalake-face';

// 1. Initialize once at app start.
await DatalakeFace.initialize({
  serverPubKey: SERVER_PUB_KEY,  // Uint8Array(32) embedded at build time
});

// 2. Ingest a signed gallery bundle (host app fetched it earlier when online).
await DatalakeFace.ingestBundle(siteBundle, 'SITE-A');

// 3. On an attendance button tap:
const frames = await captureFrames({ target: 5, windowMs: 1500 });
const result = await DatalakeFace.identify({
  bundle: siteBundle,
  siteId: 'SITE-A',
  frames,
  policy: 'standard',
});
if (result.match) { /* allow access */ }

// 4. Background AWS sync (offline-first; purges local audit copies on success).
const engine = new SyncEngine({
  uploader: new HttpsUploader('https://api.datalake.nhai.gov.in/v1/face/audit'),
});
await engine.start();
```

## File layout

```
reactnative/
├── package.json
├── src/
│   ├── index.ts                  # public JS API (DatalakeFace, SyncEngine)
│   ├── NativeDatalakeFace.ts     # TurboModule spec
│   ├── types.ts                  # DTOs + ReasonCode/Severity enums
│   └── syncEngine.ts             # AWS sync + retry + local purge
├── android/
│   ├── build.gradle              # CMake → ../../cpp
│   └── src/main/java/in/gov/nhai/datalake_face/
│       ├── DatalakeFaceModule.kt # NativeModule + JNI bridge
│       └── DatalakeFacePackage.kt
├── ios/
│   ├── DatalakeFace.swift        # Swift module + Obj-C++ bridge stub
│   └── DatalakeFace.m            # RCT_EXTERN_MODULE wiring
├── datalake-face.podspec
└── example/
    ├── App.tsx                   # demo screen
    ├── camera.ts                 # vision-camera worklet outline
    ├── config.ts
    └── galleryBundle.ts
```

## What's wired today

| Piece | Status |
|---|---|
| TypeScript public API surface | complete |
| `SyncEngine` + `HttpsUploader` | complete, with backoff + idempotency |
| Audit-queue API (`enqueue` / `drain` / `purgeAuditEntries`) | complete (JNI + Obj-C++ impl, tested) |
| **Face recognizer** (`embedAligned`) | complete — C++ ONNX, wired JNI + Obj-C++ + Swift + TS; **verified cosine 1.0 vs Python** (`cpp/test/recognizer_test.cpp`) |
| Android Kotlin module + JNI adapter `.cpp` | complete |
| iOS Swift module + Obj-C++ bridge `.mm` | complete |
| Codegen-shaped TurboModule spec | complete |
| Podspec, build.gradle (onnxruntime deps) | complete |

## What still needs wiring (host + device build)

| Piece | Where |
|---|---|
| Camera detect + 5-pt align → 112×112 BGR crop | Host app worklet (vision-camera frame processor); feeds `embedAligned` |
| PAD model weights (MiniFASNet / CDCN) on device | drop into `models/`; same ONNX path as the recognizer |
| Full `identify()` orchestration on device | compose `embedAligned` + bundle decrypt (`bundle.cpp`, done) + gallery scan |
| First device build of ONNX RT | Android Prefab module name / iOS pod header path may need a one-line tweak |

The recognizer — the hard ML core — is done and proven byte-equivalent
to the Python reference. The remainder is camera glue + a device build.

## Performance

Target: **< 1 s** end-to-end for `verify` / `identify` on a Snapdragon
680 / Dimensity 700, single CPU core path. Detailed per-stage budget in
[`docs/superpowers/specs/2026-05-26-v1.2-sub-second-budget.md`](../docs/superpowers/specs/2026-05-26-v1.2-sub-second-budget.md).

## Offline operation

The SDK is 100% offline at runtime. The only network traffic this
package can produce comes from:

- The host app fetching new signed gallery bundles (separate code path,
  not in this SDK).
- The `SyncEngine` draining audit events to AWS when network is up.
  This is opt-in (the engine is only constructed if the host wires
  it up).

There is no telemetry, no usage analytics, and no model download at
runtime. Models are bundled at build time.
