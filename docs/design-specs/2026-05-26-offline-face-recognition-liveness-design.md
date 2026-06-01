# Datalake 3.0 — Offline Face Recognition + Liveness SDK

**Status:** Draft for approval
**Date:** 2026-05-26
**Owner:** Datalake 3.0 mobile platform team
**Module name:** `datalake_face`

## 1. Purpose

Add a fully offline, lightweight, high-accuracy face recognition and liveness detection capability to the Datalake 3.0 cross-platform mobile app. The module must keep operating in zero-network zones (toll plazas, project sites, remote roadworks) where Datalake is deployed, must not depend on cloud inference at any point of a recognition or liveness check, and must integrate without changing Datalake's existing screen architecture.

## 2. Non-goals

- The SDK does not own camera UI. The host app supplies frames.
- The SDK does not own identity. Subject IDs and biographic data live in the Datalake server.
- The SDK does not sync. Bundle fetch and template upload are the host's responsibility.
- The SDK does not detect rooted/jailbroken devices or implement broader RASP — that belongs in the host app.
- 3D silicone masks and live deepfakes are out of scope for v1 (documented limitations; addressed in v2 model swap).

## 3. Target platforms and device floor

- Cross-platform mobile: Android and iOS, single core.
- Device floor: Android 8.0+ on 2 GB RAM ARMv8 phones; iOS 14+ on iPhone 8+.
- Mid-range and above: NPU / GPU / Core ML accelerated automatically via adaptive delegate selection.

## 4. Architecture

### 4.1 Layered structure

```
Datalake 3.0 host app
        │ FaceFrame DTO
plugin facade  (Dart or TypeScript — TBD by host framework)
        │ FFI (Pigeon / JSI)
C++ core   (libdatalake_face)
        │ JNI / Obj-C++
Android shim                iOS shim
```

The C++ core owns the entire ML pipeline, the encrypted scratch store, the delegate manager, and the crypto. The native shims own only OS-specific things: Keystore/Keychain access, NNAPI/Core ML delegate construction, and file-system paths. The plugin facade owns nothing but DTO marshalling.

### 4.2 Core components

| Component | Responsibility |
|---|---|
| `FrameRouter` | Receives `FaceFrame`s from host, normalizes pixel format (YUV→RGB), applies rotation, feeds a bounded SPSC queue. |
| `Pipeline` | Runs five-stage detect → quality-gate → align → recognize → liveness graph on a single dedicated thread. |
| `DeviceProfiler` | One-shot capability probe at first init; caches verdict on disk. Re-probes after OS upgrade. |
| `DelegateManager` | Builds and pools TFLite interpreters with the chosen delegate per model. |
| `BundleStore` | Verifies, decrypts, persists, and queries signed gallery bundles. Wraps SQLCipher. |
| `KeyStore` | Owns the device X25519 keypair and SQLCipher DB key. Hardware-backed where available. |
| `TamperJournal` | Append-only encrypted log of `security`-class events for later host-driven upload. |
| `EvalHooks` | Compile-time-flagged taps that let the desktop eval harness use the exact same pipeline. |

### 4.3 Threading

A single pipeline thread holds warm TFLite interpreters for the SDK lifetime. Host camera thread enqueues frames into a depth-2 SPSC queue; on full, newest replaces oldest (drop-old policy). Public API calls block the caller's coroutine/future until result or timeout. Concurrent API calls serialize.

## 5. Model pipeline

All weights are MIT/Apache-2.0, shipped as TFLite flatbuffers in the binary, SHA-256 pinned.

| Stage | Model | Size (INT8) | Notes |
|---|---|---|---|
| Detect | BlazeFace short-range (MediaPipe, Apache-2.0) | ~0.4 MB | Largest-face selection; skipped when tracking. |
| Quality gate | Rule-based on keypoints | 0 MB | Reject if face <120 px, |yaw| or |pitch| >25°, Laplacian-variance blur <80, mean luma <30 or >225. |
| Align | 5-point similarity transform → 112×112 | 0 MB | Standard ArcFace crop. |
| Recognize | EdgeFace-XS (MIT, Idiap/IIT-Madras 2023) INT8 | ~6 MB | 512-d L2-normalized embedding. Published TAR ≈ 99.73% LFW, ≈ 96.7% IJB-C TAR@FAR=1e-4. |
| Liveness — passive | MiniFASNet-V2-SE (Silent-Face-Anti-Spoofing, Apache-2.0) INT8, dual-input | ~2 MB | RGB 80×80 + 80×80 patch. AUC ≈ 0.98 on CelebA-Spoof. |
| Liveness — active fallback | EAR + yaw-delta geometry from FaceMesh-lite landmarks | shares mesh (~1.6 MB) | Triggered on borderline PAD or for enrollment / high-risk verify. Single combined challenge: blink + slight head turn. |

**Total disk:** ~10 MB weights + ~3 MB TFLite runtime per ABI = ≤ 25 MB stripped per ABI including symbols.
**Latency targets:** end-to-end median < 250 ms on mid-range, < 700 ms on low-end floor.
**Peak RAM:** < 300 MB during a sustained identify loop.

## 6. Adaptive runtime

On first init the `DeviceProfiler` runs ~150 ms of probes:

1. Build NNAPI delegate, run a 2-op smoke graph, compare to CPU reference. Accept if max abs drift < 1e-4 and latency lower → use NNAPI for detection and recognition.
2. Else try GPU (Android) / Core ML (iOS) delegates with same drift gate.
3. Else fall back to XNNPACK with 4 CPU threads.
4. PAD always runs on XNNPACK — too small to gain from NPU dispatch, and avoiding dispatch keeps total wall time lower.

The verdict is cached at `app-private/datalake_face/profile.json`. Re-probed when OS build fingerprint changes. A drift event during normal operation (any model output diverging > 1e-3 from the CPU reference on a periodic 1-in-1000 canary call) demotes the affected stage to XNNPACK and logs `RUNTIME_DELEGATE_DRIFT`.

## 7. Public API

Dart shown. Kotlin / Swift / TypeScript facades mirror 1:1.

```dart
class DatalakeFace {
  static Future<void> initialize({
    required Uint8List serverPubKey,        // Ed25519, pinned at build time
    LogLevel logLevel = LogLevel.warn,
  });

  Future<Template> enroll({
    required Stream<FaceFrame> frames,
    Duration timeout = const Duration(seconds: 8),
  });

  Future<VerifyResult> verify({
    required Template reference,
    required Stream<FaceFrame> frames,
    VerifyPolicy policy = VerifyPolicy.standard,
  });

  Future<IdentifyResult> identify({
    required GalleryBundle bundle,
    required Stream<FaceFrame> frames,
    IdentifyPolicy policy = IdentifyPolicy.standard,
  });

  Future<LivenessResult> livenessOnly({
    required Stream<FaceFrame> frames,
    LivenessMode mode = LivenessMode.hybrid,
  });

  Future<void> ingestBundle(GalleryBundle bundle);   // verify and store
  Future<void> purge(String subjectId);
  Future<DataInventory> getDataInventory();
  Future<List<SecurityEvent>> getSecurityJournal({bool consume = false});
}
```

Three policy profiles ship preset: `standard` (operational thresholds), `strict` (raised thresholds, always-active liveness), `loose` (inspector-geotag — false negatives hurt more than false positives). Threshold values are not exposed as raw numbers to hosts.

### Default thresholds (internal, baked per profile)

| Profile | `τ_verify` | `τ_identify` | margin | PAD pass | PAD borderline band |
|---|---|---|---|---|---|
| standard | 0.42 | 0.48 | 0.06 | ≥ 0.85 | [0.55, 0.85] |
| strict | 0.46 | 0.52 | 0.08 | ≥ 0.90 | [0.65, 0.90] |
| loose | 0.38 | 0.45 | 0.05 | ≥ 0.75 | [0.50, 0.75] |

## 8. Data flow

### 8.1 Enroll

1. Capture 5 quality-passing frames over ~1.5 s within |yaw| ≤ 15°.
2. Run active liveness challenge during capture (one blink + slight head turn).
3. Per frame: detect → align → embed.
4. Mean-pool five 512-d embeddings, re-L2-normalize → final template.
5. Return `Template { embedding, qualityScore, captureMeta, sdkVersion, modelVersion }`. No image, no landmarks leave the SDK.

### 8.2 Verify (1:1)

1. Host passes reference `Template` + frame stream.
2. Detect → quality-gate → passive PAD → align → embed → cosine vs reference.
3. Match iff `cos ≥ τ_verify` AND `P(real) ≥ pad_pass`.
4. If `P(real) ∈ borderline`, run active challenge first.
5. Return `VerifyResult { match, score, livenessMode, qualityScore, reasonCodes }`.

### 8.3 Identify (1:N)

1. Host passes `GalleryBundle` + frame stream.
2. Bundle verified and decrypted into RAM (see §9).
3. Per probe frame: detect → quality-gate → passive PAD → align → embed → linear cosine scan.
4. Match iff `top ≥ τ_identify` AND `top − second ≥ margin` AND `P(real) ≥ pad_pass`.
5. Bundle plaintext wiped from RAM at call end.
6. Return `IdentifyResult { topK, livenessMode, reasonCodes }`.

### 8.4 Liveness-only

Detect → quality-gate → passive PAD (and active if `mode == hybrid` and borderline) → return `LivenessResult { real, score, mode }`.

## 9. Signed gallery bundle

Issued by the Datalake server. Consumed only by `datalake_face`.

```
GalleryBundle (CBOR)
├── header
│   ├── version: u8
│   ├── bundleId: uuid
│   ├── deviceId: bytes32        # bound to one device install
│   ├── siteId: string
│   ├── issuedAt: i64            # monotonic per siteId on this device
│   ├── expiresAt: i64           # default issuedAt + 30 days
│   ├── grace: bool              # allow STALE_GALLERY past expiry
│   └── subjectCount: u32
├── wrappedKey: bytes            # AES-256 bundle key wrapped to device X25519 pubkey
├── ciphertext: bytes            # AES-256-GCM over array<{subjectId, embedding[512×int8], scale: f32}>
├── nonce: bytes12
└── signature: bytes64           # Ed25519 over (header || wrappedKey || ciphertext || nonce)
```

- **Signature key** Ed25519, server public key pinned in the SDK binary at build time. Rotation = new SDK build.
- **Encryption key** AES-256-GCM, wrapped to the device's X25519 public key. A stolen bundle is useless on any other device.
- **Embedding compression** float32 → int8 with per-bundle scale. Measured cosine drift ≤ 1e-3 vs float32. ~520 bytes/subject. 10 000 subjects ≈ 5 MB encrypted.
- **Anti-replay** SDK tracks the highest `issuedAt` ever accepted per `siteId` and rejects older bundles.
- **Expiry** Past `expiresAt` and `grace=false` → `BUNDLE_EXPIRED`. With `grace=true` → identify proceeds with `STALE_GALLERY` warning.

## 10. Persistence

| Item | Storage | Lifetime |
|---|---|---|
| Device X25519 keypair | Hardware Keystore / Keychain | App install |
| SQLCipher DB key | Keystore-wrapped 32 B random | App install |
| Cached gallery bundles | Encrypted SQLite (SQLCipher) | Until expiry or `purge` |
| Anti-replay nonces, telemetry counters | Encrypted SQLite | 90-day rolling |
| Tamper journal | Encrypted append-only file, FIFO ≤ 1000 events | Until host consumes |
| Model weights | App bundle (read-only) | App install |
| Live frames, landmarks, live embeddings | RAM only | Duration of one API call |

Live face data never touches disk — non-negotiable.

## 11. Error handling

Every API returns either a typed result or `FaceError { code, severity, message }`. Codes and severities:

| Code | Severity |
|---|---|
| `NO_FACE`, `MULTIPLE_FACES`, `FACE_TOO_SMALL`, `OFF_CENTER`, `EXTREME_POSE`, `LOW_LIGHT`, `OVEREXPOSED`, `BLURRY` | retryable |
| `PAD_BORDERLINE_ESCALATED` | informational |
| `STALE_GALLERY` | warning |
| `PAD_FAIL`, `LOW_SIMILARITY`, `AMBIGUOUS_MATCH`, `MODEL_LOAD_FAILED` | fatal |
| `BUNDLE_EXPIRED`, `BUNDLE_SIGNATURE_INVALID`, `BUNDLE_DEVICE_MISMATCH`, `BUNDLE_REPLAY` | security |
| `RUNTIME_DELEGATE_DRIFT` | warning |

`security`-class events append to the tamper journal. The SDK never raises raw scores in UI strings; the host maps codes to localized user-facing messages.

Cooldowns: 3 consecutive `LOW_SIMILARITY` → 5-minute lock. 1 `PAD_FAIL` → 30-second cooldown before retry.

## 12. Threat model and defenses

| Attack | Defense |
|---|---|
| Printed photo | MiniFASNet texture/moiré; active fallback |
| Phone-screen replay | MiniFASNet patch stream; reflection cues |
| Cutout-eye / cutout-mouth print | Active EAR blink |
| Looped video | Active yaw delta + 250 ms randomized challenge delay |
| Static deepfake image | Same as photo |
| Tampered model file | SHA-256 pin → `MODEL_LOAD_FAILED` |
| Debugger / dynamic instrumentation in release | `PT_DENY_ATTACH` (iOS), debuggable-flag refusal (Android) |
| Replayed gallery bundle | Monotonic `issuedAt` per siteId |
| Cross-device gallery theft | AES key wrapped to device X25519 pubkey |
| 3D silicone mask, live deepfake | **Out of scope v1.** Documented; v2 adds Style-PAD model. |

## 13. Privacy

- Biometric images never leave device.
- Templates are 512-d L2-normalized vectors, not practically invertible to recognizable faces. They are the only biometric data the host receives.
- Inside the SDK, live captures are pseudonymous — `subjectId` enters only at the API boundary for identify hits.
- `purge(subjectId)` writes a local-revocation overlay; identify skips revoked subjects without rewriting the signed bundle.
- `getDataInventory()` returns a structured description of stored data for DPDP-2023 reports.

## 14. Versioning and upgrade

- Two version axes: `sdk.version` (semver) and `model.version` (integer).
- Templates carry `model.version`; cross-version verify refuses with a typed error.
- A `models.manifest.json` in the assets directory points at active weights. The v2 high-security upgrade is a new manifest + larger weights — no API change.
- Server-side re-enrollment: a desktop build of the same core exposes `reembed(image) → Template` so the server can migrate users from a stored enrollment image without recapturing.

## 15. Evaluation harness

The same C++ core compiles for desktop. The `eval/` tool loads frozen test sets and emits a JSON report. CI blocks merge on any regression past these bounds.

| Suite | Metric | Bound v1 |
|---|---|---|
| `face-recognition/lfw` | TAR @ FAR=1e-4 | ≥ 99.0% |
| `face-recognition/ijbc-light` | TAR @ FAR=1e-4 (1 k pairs) | ≥ 95.0% |
| `face-recognition/nhai-field` | Top-1 identify | ≥ 97.5% |
| `liveness/celeba-spoof-mini` | AUC | ≥ 0.97 |
| `liveness/nhai-pad-field` | BPCER @ APCER=1% | ≤ 3% |
| `runtime/latency` | E2E median (Snapdragon 680, Dimensity 700, iPhone 11, Pixel 6a) | < 250 ms mid / < 700 ms low |
| `runtime/memory` | Peak RSS, 5-min identify loop | < 300 MB |
| `runtime/binary-size` | Stripped per-ABI | < 25 MB |
| `numeric/delegate-drift` | Max cosine drift CPU vs accelerator | < 1e-3 |

## 16. Tests

- **C++ core** GoogleTest. Per-stage golden-input fixtures. Crypto KAT vectors. libFuzzer targets: `bundle_fuzz`, `nonce_fuzz`.
- **Models** Golden-input → golden-output checks per model, version-pinned. Detects accidental weight swaps.
- **Android bridge** Robolectric + Espresso for camera path + Keystore wiring.
- **iOS bridge** XCTest + Keychain wiring.
- **Plugin facade** `flutter_test` / Jest over a mock native channel.
- **End-to-end** `example/` demo app runs enroll → identify → liveness with bundled video fixtures; CI asserts pass.

## 17. Deliverables

1. `libdatalake_face` C++ core (Android `.so` per ABI, iOS `.xcframework`).
2. Plugin facade for the chosen host framework (Flutter or RN — decided at integration kickoff).
3. `models.manifest.json` v1 with EdgeFace-XS + MiniFASNet-V2-SE + BlazeFace + FaceMesh-lite.
4. Desktop `eval` binary + frozen evaluation report.
5. Server-side reference: bundle issuance code (Ed25519 signing, X25519 key-wrap, CBOR layout) in a small Go or Rust module.
6. Integration guide with reason-code → UX-string mapping examples.
7. Tamper-journal viewer reference.

## 18. Risks and open questions

| Risk | Mitigation |
|---|---|
| EdgeFace-XS INT8 underperforms float reference on hard NHAI-field cases | Eval harness's `nhai-field` suite gates merges; can swap to MobileFaceNet-Large variant at the same API. |
| NNAPI vendor driver quantization differs across OEMs | Drift gate auto-demotes to XNNPACK; tested on the four reference devices. |
| Active liveness fails in bright sun where screen prompts are unreadable | Prompt uses a large icon + haptic + audio cue, all configurable by the host. |
| Long offline window expires bundles | `grace=true` bundles let identify continue with `STALE_GALLERY` warning. |
| Host framework decision (Flutter vs RN) not yet made | Facade is a thin DTO layer; both can be built from the same core in <1 week of work. |

## 19. Out of scope (called out for v2)

- 3D-mask PAD and live-deepfake PAD (Style-PAD model swap, no API change).
- Server-side re-enrollment workflow productization.
- Iris / fingerprint fusion.
- Group identification (multiple faces per frame).

---

**Approval gate:** when this document is approved, the next step is to invoke the `writing-plans` skill and produce the implementation plan.
