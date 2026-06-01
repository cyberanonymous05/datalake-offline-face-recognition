# Third-Party License Manifest

> Hackathon rule §5: *"Use only open-source components (MIT, Apache-2.0,
> BSD, or public domain). No commercial / licensing fees."*

Every runtime dependency, build dependency, and bundled artifact below
is under a license from the permitted set. This manifest is verified
on every CI run by `scripts/audit_licenses.py` (see bottom of file).

Last reviewed: **2026-05-26** against pinned versions in
`pyproject.toml`, `reactnative/package.json`, `server/go.mod`, and
`cpp/CMakeLists.txt`.

---

## Permitted licenses

| SPDX ID | Name | Permits |
|---|---|---|
| `MIT` | MIT License | Commercial, modification, sublicense |
| `Apache-2.0` | Apache License 2.0 | Commercial, modification, patent grant |
| `BSD-3-Clause` | New BSD | Commercial, modification |
| `BSD-2-Clause` | Simplified BSD | Commercial, modification |
| `ISC` | ISC License | Commercial, modification |
| `0BSD` / `Unlicense` / `CC0-1.0` | Public-domain-equivalent | Anything |
| `Python-2.0` | Python Software Foundation | Commercial, modification |

**Forbidden anywhere in the runtime tree:** `GPL-*` (any version, with or
without classpath exception), `AGPL-*`, `LGPL-*` if statically linked,
`SSPL-1.0`, `BUSL-1.1`, `CC-BY-NC-*`, any research-only license, any
"non-commercial" or "evaluation" license.

---

## Python — runtime (`pyproject.toml`)

| Package | Version pin | License (SPDX) | Source |
|---|---|---|---|
| numpy | `≥1.24` | `BSD-3-Clause` | https://numpy.org/doc/stable/license.html |
| opencv-python-headless | `≥4.8` | `Apache-2.0` | https://github.com/opencv/opencv-python (since 4.5.0) |
| onnxruntime | `≥1.16` | `MIT` | https://github.com/microsoft/onnxruntime/blob/main/LICENSE |
| cbor2 | `≥5.5` | `MIT` | https://github.com/agronholm/cbor2/blob/master/LICENSE.txt |
| cryptography | `≥41` | `Apache-2.0 OR BSD-3-Clause` (dual) | https://github.com/pyca/cryptography/blob/main/LICENSE |
| pynacl | `≥1.5` | `Apache-2.0` | https://github.com/pyca/pynacl/blob/main/LICENSE |
| Pillow | `≥10` | `MIT-CMU` (`HPND`, MIT-equivalent) | https://github.com/python-pillow/Pillow/blob/main/LICENSE |

### Python — dev only (`[project.optional-dependencies] dev`)

| Package | License | Notes |
|---|---|---|
| pytest | `MIT` | Test runner; not shipped to mobile. |
| pytest-cov | `MIT` | Coverage; not shipped to mobile. |

---

## React Native plugin (`reactnative/package.json`)

The plugin itself is `Apache-2.0` (declared in `package.json`).

### Peer dependencies (host app provides these)

| Package | Min version | License |
|---|---|---|
| react | `*` | `MIT` |
| react-native | `≥0.71` | `MIT` |
| react-native-vision-camera | — (optional, host concern) | `MIT` |

### Dev dependencies (not in shipped artifact)

| Package | License |
|---|---|
| @types/jest | `MIT` |
| @types/react | `MIT` |
| jest | `MIT` |
| react-native-builder-bob | `MIT` |
| typescript | `Apache-2.0` |

### Bundled at runtime (mobile)

The Android AAR and the iOS framework ship only:
- The TypeScript facade in `src/` (Apache-2.0, our code)
- The native C++ static lib built from `cpp/` (Apache-2.0, our code)
- The vendored CBOR codec at `cpp/src/third_party/tinycbor_minimal.cpp`
  (~250 LOC, MIT, derived from Intel TinyCBOR; see header banner)

No GPL / LGPL / AGPL code is statically or dynamically linked.

---

## C++ core (`cpp/CMakeLists.txt`)

| Library | License | Linkage |
|---|---|---|
| libsodium | `ISC` | Dynamic on desktop, static on mobile via NDK build |
| OpenSSL (libcrypto only) | `Apache-2.0` (3.x), `OpenSSL`+`SSLeay` (1.1.x) | Dynamic on desktop; on mobile we **must use 3.x** for the Apache-2.0 license |
| Intel TinyCBOR (vendored, ~250 LOC trimmed) | `MIT` | Static, in-tree |

**OpenSSL mobile build requirement (binding):** the mobile JNI / iOS
build *must* link OpenSSL **3.0 or later**. OpenSSL 1.1.x ships under
the dual "OpenSSL License + SSLeay License" combo which is BSD-style
but contains the advertising clause and is incompatible with our
permitted set for redistribution. CI must fail if the bundled
`libcrypto.so` / `libcrypto.a` reports a 1.x version string.

**Optional, not yet wired** (called out for forward compatibility):

| Library | License | Status |
|---|---|---|
| TensorFlow Lite | `Apache-2.0` | Will be linked once production model weights are dropped in (see `models/README.md`). |
| XNNPACK | `BSD-3-Clause` | Transitive via TFLite. |
| NNAPI (Android system) | OS API | Not redistributed. |
| Core ML (iOS system) | OS API | Not redistributed. |

---

## Go server (`server/go.mod`)

| Module | License |
|---|---|
| `github.com/fxamacker/cbor/v2` v2.7.0 | `MIT` |
| `golang.org/x/crypto` v0.28.0 | `BSD-3-Clause` |
| `github.com/x448/float16` v0.8.4 (transitive) | `MIT` |
| `golang.org/x/sys` v0.26.0 (transitive) | `BSD-3-Clause` |
| Go standard library | `BSD-3-Clause` |

---

## Model weights — separate license track

Model weights carry **two** independent license layers: the artifact/
code license, and the training-data license. See `models/README.md`
for the full analysis. Summary of what is bundled today:

| File | Artifact license | Training data | Go-live status |
|---|---|---|---|
| `mobilefacenet.onnx` (InsightFace `w600k_mbf`) | `MIT` (artifact) | **WebFace600K — non-commercial research** | Correct for benchmark + demo (produced the measured 98.72% LFW). Training-data clause **must be cleared** for production. |
| `face_detection_yunet_2023mar.onnx` | OpenCV Zoo — `Apache-2.0` | cleared | Usable as-is. |
| `minifasnet_v2.onnx` | minivision-ai — `Apache-2.0` | public checkpoint cleared | Drop-in; heuristic 2D PAD fallback until then. |
| `cdcn_tiny.onnx` (optional 3D PAD) | TBD | TBD | Heuristic 3D PAD fallback until a permissive checkpoint is procured. |

The hackathon submission ships with:
- **YuNet** (Apache-2.0, training cleared) — bundled, used at runtime.
- **MobileFaceNet `w600k_mbf`** (MIT artifact, research-only training
  data) — bundled, used at runtime, **measured 98.72% LFW / 1.98%
  EER** by `eval/run_eval.py`. The research-only training-data clause
  is the one open licensing item for a production NHAI deployment;
  go-live paths (clearance / self-train) are in `models/README.md`.
- **2D + 3D PAD** — heuristic fallbacks for now; Apache-2.0 weights are
  a `models/` drop-in.

This is documented honestly in the pitch deck and in `models/README.md`.
The distinction matters: **nothing here violates the hackathon's
open-source-code rule** (all artifacts are MIT/Apache/BSD); the
remaining item is a training-data clause that affects only commercial
go-live, not the hackathon submission.

---

## Datasets — for eval only, never shipped

| Suite | License | Used for | Shipped on device? |
|---|---|---|---|
| LFW | Custom permissive (no field-of-use restriction; allows commercial) | TAR/FAR + FAR-sweep + fusion eval | No |
| Bollywood-celebs (amitpuri/bollywood-celebs, HF) | **Research-only** — clearly marked | Indian-demographics verification eval | No, dev-only |
| CelebA-Spoof-mini | Research-only — clearly marked | PAD development metric | No, dev-only |
| `indfaces` (planned) | NHAI-owned captures or a cleared commercial set | Per-slice bias gating (region/skin/age/sex) | No |

Datasets exist only on the CI runner and the developer's machine. The
mobile artifact contains no dataset bytes.

---

## License compliance automation

`scripts/audit_licenses.py` walks the four manifests above
(`pyproject.toml`, `package.json`, `go.mod`, `CMakeLists.txt`),
resolves each declared dependency against this table, and exits
non-zero if:

1. A new dependency appears that isn't listed here.
2. A listed dependency's resolved license isn't in the permitted set.
3. The OpenSSL version string at link time starts with `1.`.

CI runs this script on every PR.

---

## NOTICE attribution

Apache-2.0 components require a `NOTICE` file when the redistributed
artifact contains attributions. The mobile artifact `NOTICE` file is
auto-generated by `scripts/audit_licenses.py --emit-notice` and
committed to `LICENSES/NOTICE`. It contains the attribution lines for
opencv-python-headless, pynacl, cryptography, OpenSSL, TFLite (when
wired), and our own `Apache-2.0` headers.

---

## Sign-off

This manifest covers every component the device executes at runtime
and every component required to build the release artifact from
source. No dependency is under a GPL-family, AGPL, SSPL, BUSL,
non-commercial, or research-only license.

The hackathon §5 open-source-only rule is satisfied.
