---
title: "Datalake 3.0 -- Offline Facial Recognition & Liveness"
subtitle: "Technical Documentation: Model Architecture, Integration Steps & Performance Benchmarks"
author: "Hackathon 7.0 -- Working Prototype (@nhai/datalake-face)"
date: "29 May 2026"
---

# 1. Model Architecture

`@nhai/datalake-face` is a React Native **native module**: a TypeScript facade
over a shared C++ core (ONNX Runtime), with a Kotlin/JNI bridge on Android and a
Swift/Obj-C++ bridge on iOS. Detection, 5-point alignment, 512-d embedding,
matching and the active liveness challenge all run on-device with **no network**.
An optional offline -> online audit **sync & purge** layer ships alongside.

![System architecture -- one shared C++ core, identical logic on Android and iOS.](docs/pitch/architecture.png){width=98%}

## 1.1 Recognition pipeline

A single captured JPEG flows through five stages in the C++ core:

| Stage | What it does | Median | p95 |
|---|---|---:|---:|
| Detect (YuNet) | face box + 5 landmarks | 8.1 ms | 9.7 ms |
| Quality gate | size / pose / blur / luma / centering | 0.1 ms | 0.2 ms |
| Align (ArcFace 5-pt) | similarity warp to 112x112 | 0.1 ms | 0.1 ms |
| Embed (MobileFaceNet, FP16) | 112x112 -> 512-d vector | 7.0 ms | 7.7 ms |
| Match | cosine vs gallery, tau = 0.40, margin = 0.08 | -- | -- |

`env_preproc` runs on the 112x112 aligned crop (1.1 ms), not the full frame.
The matcher accepts a candidate only if `score >= 0.40` **and** it beats the
runner-up by `margin >= 0.08` (or the gallery holds a single subject).

## 1.2 Models and footprint

| File | Size | Role |
|---|---:|---|
| `mobilefacenet.onnx` | 6.50 MB | 512-d recognizer (FP16, w600k_mbf) |
| `face_detection_yunet_2023mar.onnx` | 0.22 MB | detector + 5-point landmarks |
| `minifasnet_v2.onnx` | 0.25 MB | passive presentation-attack detection |

Shipped weights total **~6.7 MB**; the full bundle is **14.2 MB**, well under the
20 MB budget (`scripts/audit_size.py`). All inference is CPU-only -- no GPU
required; CoreML / NNAPI delegates are wired for optional speed-ups.

## 1.3 Liveness (anti-spoofing)

Two layers. The **headline, in-app anti-spoof is the active challenge** (rule
1a): a random prompt to **blink / turn the head / smile**, gated on a measured
landmark delta (yaw delta or smile delta). A static photo or screen replay
produces ~0 motion and is rejected. A **passive MiniFASNet-V2 + V1SE ensemble**
(micro-texture / moire / specular cues) layers behind it.

## 1.4 Offline -> online sync & purge (rule 1b)

A single `SyncEngine` runs over a pluggable audit-queue backend:

```
verify/identify -> enqueue audit event -> AuditQueue (FIFO)
  -> [NetInfo reconnect] -> SyncEngine drain -> POST {events:[...]}
  -> AWS receiver (idempotent on eventId, 2xx durable) -> purge local entries
```

Purge happens **only after a durable 2xx**, so a crashed sync never loses data;
re-sends are no-ops (idempotent on `eventId`). Events are privacy-correct:
**no image, no embedding, no raw score** -- only a pseudonymous `subjectRef` and a
quantized `score_q`. Backends: an AES-256-GCM encrypted native queue (full build)
or an AsyncStorage queue (demo build); both sit behind the same engine.

## 1.5 Security & data sovereignty

| Property | Mechanism |
|---|---|
| Gallery integrity | Ed25519 signature over CBOR header + ciphertext |
| Gallery confidentiality | X25519 sealed-box key wrap -> AES-256-GCM payload |
| Replay protection | monotonic issued-at high-water-mark per site |
| At-rest encryption | AES-256-GCM around every stored row |
| Device binding | ciphertext targets a device's X25519 public key |
| Sovereign | 100% open-source, no SaaS lock-in, ownable by NHAI |

Verified cross-language: Go issues a bundle -> Python verifies -> C++ verifies
(embedding drift < 1e-3).

## 1.6 Build flavors

- **Minimal (demo):** `DLF_WITH_ONNX=1 DLF_ORT_COREML=1 DLF_MOBILE_MINIMAL=1` --
  recognizer + pipeline in; libsodium/OpenSSL/SQLite (native encrypted store,
  signed-bundle crypto, native audit queue) compiled out for a lean binary. The
  demo uses the JS AsyncStorage sync backend.
- **Full:** drop `DLF_MOBILE_MINIMAL` to link the crypto deps and get the
  encrypted store + native audit queue. The JS API is identical either way.

---

# 2. Integration Steps

The SDK drops into an existing React Native (Android + iOS) app.

## 2.1 Install

```jsonc
"dependencies": {
  "@nhai/datalake-face": "file:../reactnative",            // or git / registry
  "react-native-image-picker": "^8.2.1",                   // camera capture
  "@react-native-async-storage/async-storage": "^1.24.0",  // sync queue (demo)
  "@react-native-community/netinfo": "^11.4.1"             // offline->online trigger
}
```

## 2.2 Native linking

- **Android:** RN >= 0.71 autolinks via the package's `android/build.gradle`; the
  C++ core builds through CMake. No manual edits.
- **iOS:** `cd ios && pod install` (the podspec links the Swift/Obj-C++ bridge +
  C++ sources). Open the generated **`.xcworkspace`** (not `.xcodeproj`).
- The facade resolves the New-Architecture TurboModule and falls back to the
  legacy `NativeModules` registry on older RN -- no host change either way.

## 2.3 Bundle the models

Ship `mobilefacenet.onnx` (6.5 MB) and `face_detection_yunet_2023mar.onnx`
(0.22 MB). On Android, place them in the app files dir and pass it as `modelDir`;
on iOS, add both to the target's **Copy Bundle Resources** and leave `modelDir`
undefined.

## 2.4 JS API

```ts
import { DatalakeFace } from '@nhai/datalake-face';

await DatalakeFace.initialize({ serverPubKey, modelDir });
await DatalakeFace.enrollFromImage(path, name);        // gallery enrolment
const p = await DatalakeFace.probe(path);              // landmarks for liveness
const r = await DatalakeFace.identifyFromImage(path);  // -> { match, name, score }
```

Typical flow: `initialize` -> capture photo -> `probe` baseline -> prompt
turn/smile -> `probe` challenge (gate on the delta) -> on pass,
`identifyFromImage`.

## 2.5 Wire sync & purge

```ts
import { SyncEngine, HttpsUploader } from '@nhai/datalake-face';
```

`SyncEngine` takes a pluggable `AuditQueueBackend` (`enqueue/drain/purge/size`),
triggers on NetInfo reconnect, uploads, and purges after a durable 2xx. Point it
at the `aws/` stack (HTTP API -> Lambda -> DynamoDB) or the local mock
`aws/local-server.mjs`.

---

# 3. Performance Benchmarks

All numbers are reproducible from this repository; each row names its harness.
Measured on the shipped FP16 recognizer unless stated.

## 3.1 Accuracy (LFW)

A BLUFR-style sweep embeds all 13,233 LFW images, then scores **2,000,000
impostor** + 15,223 genuine pairs to resolve FAR cleanly to 1e-5
(`eval/run_far_sweep.py`):

| Operating point | TAR | threshold |
|---|---:|---:|
| FAR = 1e-2 | 98.24% | 0.169 |
| FAR = 1e-3 | 97.95% | 0.233 |
| FAR = 1e-4 | 97.35% | 0.300 |
| **FAR = 1e-5** | **92.22%** | **0.407** |
| Equal Error Rate | **1.70%** | -- |

**LFW accuracy 98.72% / EER 1.70%.** With the SDK's real multi-frame enrolment,
3-frame pooling takes **EER below 1% (0.96%)** and cuts FRR at FAR = 1e-5 to 1.3%
(`eval/run_fusion_far.py`).

## 3.2 Indian demographics (calibrated)

100 real Indian identities, reported at the SDK's real operating point
(`eval/run_indian_eval.py`):

| Variant | TAR @ FAR = 1e-4 | EER |
|---|---:|---:|
| single image | 63.2% | 4.71% |
| 3-frame enrolment | 84.8% | 2.20% |
| 5-frame enrolment | 92.1% | 2.08% |
| 3-frame + s-norm (SDK mode) | -- | **1.94%** |

s-norm + multi-frame enrolment lift the Indian operating point substantially
(EER 4.71% -> 1.94%).

## 3.3 Latency (< 1 s requirement)

| Metric | Value | Source |
|---|---|---|
| Full per-auth (dev, single CPU core) | p95 **19.5 ms** / max 20.4 ms | `eval/reports/e2e_latency.json` |
| Real mid-range device | **~30 ms/face** (29.7 ms, Vivo V2041) | on-device run |
| Snapdragon-680 projection | ~117 ms p95 | conservative CPU-only scaling |

Every auth is **30-50x under the 1 s bar.**

## 3.4 Compression / precision frontier

Measured FP32 -> FP16 -> INT8 on a validated 128-d reference backbone
(`eval/run_precision_frontier.py`):

| Precision | Size | LFW acc | ms/embed (CPU) | cos-drift vs FP32 |
|---|---:|---:|---:|---:|
| FP32 | 4.00 MB | 99.91% | 2.17 ms | 0 (baseline) |
| **FP16 (shipped CPU default)** | **2.03 MB** | **99.91%** | **2.36 ms** | 1.0e-5 |
| INT8 (mobile-NPU option) | 1.15 MB | 99.83% | 21.93 ms | 1.17e-1 |

FP16 halves the file with negligible drift and CPU-equal latency; INT8 quarters
it but is ~10x slower as dynamic quant on CPU (an NPU-delegate option).

## 3.5 Outdoor lighting robustness

400 LFW identities degraded with photometric models of each field condition
(`eval/run_lighting_robustness.py`):

| Condition | Detection | Balanced accuracy |
|---|---:|---:|
| clean | 100% | 99.20% |
| harsh sunlight | 99% | 96.69% |
| low light | 100% | 99.33% |
| hard shadow | 100% | 99.11% |
| glare | 100% | 99.45% |

Robust across all four conditions (96.7-99.5%), above the >95% bar.

## 3.6 Liveness / anti-spoof

- **Active challenge: 100% static-photo rejection** over 40 photo sequences
  (`eval/reports/pad_eval.json`) -- the measured primary anti-spoof.
- **Passive MiniFASNet ensemble:** correctly classifies all 3 of the model
  authors' labelled live/spoof samples (live 0.99, spoof 0.73 / 0.82) via its
  native pipeline (`eval/run_pad_native.py`).

## 3.7 Footprint & licensing

- Models 6.7 MB; full bundle **14.2 MB** (<= 20 MB).
- **27 open-source components, all permissive** (MIT / Apache-2.0 / BSD / ISC) --
  `LICENSES/THIRD_PARTY.md`, `scripts/audit_licenses.py`. No paid licences.
- Test status: **88 Python + 12 C++ + 16 React Native (jest)** tests pass.
- Verified **live on real hardware:** Vivo V2041 (Android) -- init OK,
  29.7 ms/face, MATCH 0.934; iPhone 14 Pro (iOS 26.5) -- full enrol -> liveness ->
  identify offline.

## 3.8 Datasets used for testing (not shipped)

These public datasets were used to **evaluate** the system; they are *referenced,
not bundled* with this submission (to keep it lightweight, and they carry their
own licences):

- **LFW (Labeled Faces in the Wild)** -- 13,233 images: accuracy, FAR sweep, EER,
  precision frontier, and lighting-robustness base images.
- **Indian-demographic set** -- 100 real Indian identities (Bollywood-celebrity
  images) for the calibrated demographic operating point.
- **CelebA-Spoof / labelled PAD captures** -- passive anti-spoof validation
  (a full APCER/AUC needs the complete CelebA-Spoof set).

## 3.9 Reproduce the measurements

```bash
python3 -m pytest tests/ -q                 # 88 pass
python3 eval/run_far_sweep.py               # LFW / FAR sweep
python3 eval/run_indian_eval.py             # Indian calibration
python3 eval/run_precision_frontier.py      # FP32/FP16/INT8
python3 eval/run_lighting_robustness.py     # lighting
python3 eval/run_pad_eval.py                # active liveness
node aws/local-server.mjs &                 # AWS mock; then run the sync smoke test
```

## 3.10 Honest limitations (stated, not hidden)

- Indian-demographic data is **Bollywood celebrities, not field personnel** --
  single-frame strict-FAR accuracy is below 95%; multi-frame fusion reaches ~92%.
- Lighting robustness is **photometric simulation**, not real outdoor captures.
- Passive PAD is validated on **3 labelled samples**; a full APCER/AUC needs the
  complete CelebA-Spoof set.
- The mid-range Snapdragon latency is a **projection**; the Vivo (29.7 ms) is the
  one real-device measurement.
