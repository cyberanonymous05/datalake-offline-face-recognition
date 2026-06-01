# Production Weights for datalake_face

This directory holds the ONNX model files the SDK loads at runtime.

## What's here now

| File | Purpose | Size | Status |
|---|---|---|---|
| `mobilefacenet.onnx` | 1:1 + 1:N face recognition | 13 MB | **present** — InsightFace `w600k_mbf` (MobileFaceNet / WebFace600K). Measured **98.72% LFW accuracy, 1.98% EER** by `eval/run_eval.py`. |
| `face_detection_yunet_2023mar.onnx` | Detection + 5-point landmarks | 227 KB | **present** — OpenCV Zoo YuNet (Apache-2.0). Auto-downloaded on first init. |
| `minifasnet_v2.onnx` | Passive PAD (anti-spoof) | — | absent — heuristic 2D PAD fallback runs until dropped in. |
| `cdcn_tiny.onnx` | 3D-mask PAD | — | absent — heuristic motion-decorrelation 3D PAD runs until dropped in. |

I/O contract for the recognizer: NCHW float32, RGB, `(x-127.5)/127.5`
normalization, `1×3×112×112` in, `1×512` out, L2-normalized for cosine.

If a recognizer or PAD file is absent, the SDK runs deterministic /
heuristic fallbacks and logs a one-time warning. The eval harness flags
`recognizer_fallback=true` / `pad_fallback=true` so CI cannot
accidentally pass fallback-only metrics.

## License status of the bundled recognizer — READ THIS

`mobilefacenet.onnx` is InsightFace's `w600k_mbf` checkpoint. Two
independent license layers, as always:

1. **Code / artifact license:** InsightFace ships under **MIT**. The
   ONNX file itself is freely redistributable.
2. **Training-data license:** the weights were trained on **WebFace600K
   (WebFace42M subset)**, which is released for **non-commercial
   academic research**.

So this checkpoint is correct for **benchmarking and the hackathon
demo** (which is what produced the 98.72% LFW number), but for a
production NHAI government deployment the training-data clause must be
cleared. The two clean paths below still apply for go-live.

## Why no weights are vendored

A face-recognition deployment under permissive licensing has **two**
independent license checks, and most public repos fail one of them:

1. **Code license** of the network definition (the `.py` / `.cpp`
   describing the model graph). Most public MobileFaceNet repos are
   MIT or Apache-2.0 here.

2. **Weights license**, which inherits from the *training data*.
   Common pretrained checkpoints were trained on MS1Mv2, Glint360K,
   CASIA-WebFace, or MS-Celeb-1M — all of which are **research-only**
   and cannot be redistributed for commercial or government use.

For NHAI's government deployment under DPDP-2023 and procurement
constraints, the right answer is one of:

- **Option A — License clearance.** Procure a commercial license from
  Idiap (EdgeFace) or InsightFace (MobileFaceNet-Large). Fast, but
  costs money and creates a vendor dependency.

- **Option B — Self-train.** Train MobileFaceNet on a properly-licensed
  Indian face dataset (e.g., NHAI's own enrollment captures over time,
  or a commercial dataset like AFLW-2000-3D with a clearance). 2-4
  months of work; produces fully owned, sovereign weights. Recommended
  for v2.

- **Option C — Use the heuristic fallback in dev/UAT, swap weights at
  go-live.** What this scaffold does today. Lets the rest of the SDK
  be developed, integrated, and tested while weights procurement runs
  on a parallel track.

## Reproducible build from clean code (when you have weights cleared)

The script `scripts/fetch_models.sh` clones the canonical source repos
(foamliu/MobileFaceNet, minivision-ai/Silent-Face-Anti-Spoofing) and
runs `torch.onnx.export` to produce ONNX files. The script also copies
each repo's `LICENSE` into `models/LICENSES/` so provenance is
verifiable.

Status today (May 2026): `foamliu/MobileFaceNet`'s v1.0 release no
longer hosts the checkpoint URL the script expects, so the script's
download step needs a maintained URL pointer. Once you have a cleared
checkpoint (option A or B above), update the `CKPT` URL in the script
and re-run.

```
scripts/fetch_models.sh
```

Produces:
```
models/
├── mobilefacenet.onnx
├── minifasnet_v2.onnx
├── SHA256SUMS
└── LICENSES/
    ├── MobileFaceNet.LICENSE
    └── MiniFASNet.LICENSE
```

## Acceptance criteria for production weights

The eval harness gates weights on these bounds (`eval/bounds.json`).
LFW caps at 3000 impostor pairs so it cannot resolve FAR below
~3.3e-4 — the strict 1e-5 target lives on `ijbc-light` (550K impostor
pairs), which is the next suite to populate.

```
lfw                lfw_accuracy       >=  0.980    (measured: 0.987 ✓)
lfw                tar_at_far_1e-3    >=  0.950    (measured: 0.974 ✓)
lfw                eer                <=  0.030    (measured: 0.020 ✓)
ijbc-light         tar_at_far_1e-5    >=  0.950    (suite not yet populated)
indfaces           per-slice tar@1e-5 >=  0.95     (needs real Indian-face data)
celeba-spoof-mini  auc                >=  0.97
nhai-pad-field     bpcer_at_apcer_1pct <= 0.03
runtime/latency    median e2e         <   1000 ms
runtime/binary-size  per ABI          <   20 MB
```

The bundled `w600k_mbf` checkpoint already clears every LFW gate. The
remaining open items are the higher-resolution FAR suite (`ijbc-light`)
and real demographic data (`indfaces`).
