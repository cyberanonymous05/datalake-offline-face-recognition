# Datalake 3.0 — Offline Facial Recognition & Liveness

**Hackathon 7.0 — working prototype + source.** A secure, lightweight, **100% offline**
face-recognition + liveness SDK for React Native (Android + iOS), built to drop into
the Datalake 3.0 app so field operations keep working in zero-network zones. Plus an
opportunistic AWS audit **sync & purge** that runs only when connectivity returns.

> Proven **live on real hardware**: Vivo V2041 (Android, mid-range) — init OK, **29.7 ms/face**, MATCH **0.934**; and iPhone 14 Pro (iOS 26.5) — full enrol → liveness → identify, offline.

## 📄 Deliverables (`docs/`)

| File | What it is |
|---|---|
| **`docs/Presentation.pdf`** / **`.pptx`** | The pitch deck (17 slides, LaTeX Beamer) |
| **`docs/Technical_Documentation.pdf`** | Model architecture · integration steps · performance benchmarks |
| **`docs/Integration_Guide.pdf`** | Step-by-step integration into a React Native app |
| **`docs/architecture.png`** | System architecture diagram |
| `docs/design-specs/` | Detailed design docs (scalability, lighting, threat model, …) |
| `docs/sources/` | LaTeX / Markdown sources for the docs above |

## 📊 Headline results (measured)

| Metric | Value |
|---|---|
| LFW accuracy / EER | **98.72% / 1.70%** (TAR 92.22% @ FAR=1e-5, 2M impostor pairs) |
| Recognizer size | **6.5 MB** FP16 MobileFaceNet (full bundle 14.2 MB ≤ 20 MB) |
| Speed | **29.7 ms/face** on a real Vivo (≈33× under the 1 s bar) |
| Indian demographics (calibrated) | EER 4.71% → **1.94%** (s-norm + multi-frame) |
| Outdoor lighting | **96.7–99.5%** across sun / low-light / shadow / glare |
| Active liveness | **100% static-photo rejection** |
| Open-source | 27 components, all permissive (MIT/Apache/BSD/ISC) |
| Tests | 88 Python + 12 C++ + 16 React Native (jest) passing |

## 🗂 Repository layout

```
src/              Python reference implementation (algorithm + contracts)
cpp/              Shared C++ core (detect · align · embed · PAD · store)
reactnative/      React Native SDK — TS facade + Kotlin/JNI + Swift/Obj-C++ bridges
DatalakeFaceDemo/ Working demo app (the prototype, runnable on device)
server/           Go signed-gallery-bundle issuer
aws/              Audit sync receiver (HTTP API → Lambda → DynamoDB) + local mock
models/           Shipped ONNX weights (the algorithm)
eval/             Evaluation harnesses + result reports (eval/reports/)
scripts/          Build / size / license / latency tooling
tests/            Python test suite
LICENSES/         Per-component open-source license audit
docs/             Presentation, technical documentation, integration guide
```

## ⚙️ Setup notes (kept lightweight — fetch these, not vendored)

- **ONNX Runtime** (Apache-2.0): the native C++ build expects ONNX Runtime **1.20.1**
  under `cpp/third_party/` (`onnxruntime-osx-arm64-1.20.1/` for macOS,
  `onnxruntime-android/` for Android). Download from the official ONNX Runtime
  releases — not committed here, to keep the repo small.
- **Models**: `models/` holds the shipped weights (`mobilefacenet.onnx`,
  `face_detection_yunet_2023mar.onnx`, `minifasnet_v2.onnx`). For the iOS demo, add
  them to the Xcode target's *Copy Bundle Resources*; Android loads them from the app
  files dir (`App.tsx: MODEL_DIR`).
- **Test datasets are NOT shipped** (size + their own licences). Evaluation used
  **LFW** (13,233 images), an **Indian-demographic set** (100 identities), and
  **CelebA-Spoof** — see `docs/Technical_Documentation.pdf` §3.8.

## 🔁 Reproduce the benchmarks

```bash
python3 -m pytest tests/ -q              # 88 pass
python3 eval/run_far_sweep.py            # LFW / FAR sweep
python3 eval/run_indian_eval.py          # Indian calibration
python3 eval/run_lighting_robustness.py  # lighting
python3 eval/run_pad_eval.py             # active liveness
node aws/local-server.mjs                # AWS mock for the sync/purge demo
```

## 📜 License

All code is open-source under permissive licences (MIT / Apache-2.0 / BSD / ISC).
See `LICENSES/THIRD_PARTY.md` (27 components, audited by `scripts/audit_licenses.py`).
No additional or paid licences are required.
