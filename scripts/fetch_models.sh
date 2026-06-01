#!/usr/bin/env bash
# Reproducible weight pipeline for datalake_face.
#
# Builds the two production ONNX files this SDK expects in `models/`:
#   - mobilefacenet.onnx   (recognizer, permissive)
#   - minifasnet_v2.onnx   (PAD, Apache-2.0)
#
# Why a build script rather than a one-line curl? Trustworthy ONNX
# exports of these networks under permissive licenses are not hosted
# in any single canonical location. We pin the *source* repos (which
# DO have stable licenses) and run the export ourselves. This makes
# license provenance unambiguous and reproducible.
#
# Requires: python3, pip, git, ~2 GB of free disk.
# Outputs:  models/{mobilefacenet.onnx, minifasnet_v2.onnx} + LICENSES/

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/.build/weights"
MODELS="$ROOT/models"
LICENSES="$MODELS/LICENSES"
mkdir -p "$WORK" "$MODELS" "$LICENSES"

step() { printf "\n\033[1;36m==> %s\033[0m\n" "$*"; }

# ─────────────────────────────────────────────────────────────────────
# Common: ensure torch + onnx are available for the export step.
# ─────────────────────────────────────────────────────────────────────
step "Ensuring torch + onnx are installed (CPU only)"
# onnxscript is required by torch>=2.x's ONNX exporter (torch.onnx.export).
python3 -m pip install --quiet --upgrade 'torch>=2.1' 'onnx>=1.15' 'onnxscript>=0.1' || true

# ─────────────────────────────────────────────────────────────────────
# 1. MobileFaceNet recognizer (MIT) — foamliu/MobileFaceNet
# ─────────────────────────────────────────────────────────────────────
step "Cloning foamliu/MobileFaceNet (MIT)"
if [ ! -d "$WORK/MobileFaceNet" ]; then
  git clone --depth 1 https://github.com/foamliu/MobileFaceNet.git "$WORK/MobileFaceNet"
fi
cp "$WORK/MobileFaceNet/LICENSE" "$LICENSES/MobileFaceNet.LICENSE" 2>/dev/null || true

step "Downloading MobileFaceNet v1 checkpoint"
CKPT="$WORK/MobileFaceNet/BEST_checkpoint_r18.tar"
if [ ! -f "$CKPT" ]; then
  curl -sSL --max-time 600 -o "$CKPT" \
    "https://github.com/foamliu/MobileFaceNet/releases/download/v1.0/BEST_checkpoint_r18.tar"
fi

step "Exporting MobileFaceNet → ONNX"
python3 - <<'PY'
import os, sys
import torch
work = os.environ.get("WORK") or os.path.expanduser("~/.build/weights")
sys.path.insert(0, os.path.join(work, "MobileFaceNet"))
from mobilefacenet import MobileFaceNet
ckpt = torch.load(os.path.join(work, "MobileFaceNet/BEST_checkpoint_r18.tar"),
                  map_location="cpu", weights_only=False)
model = MobileFaceNet()
sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
# Strip "module." prefix if DataParallel-saved.
sd = {k.replace("module.", ""): v for k, v in sd.items()}
model.load_state_dict(sd, strict=False)
model.eval()
dummy = torch.zeros(1, 3, 112, 112)
out_path = os.path.join(os.environ["MODELS"], "mobilefacenet.onnx")
torch.onnx.export(
    model, dummy, out_path,
    input_names=["input"], output_names=["embedding"],
    dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
    opset_version=13,
)
print("wrote:", out_path)
PY

# ─────────────────────────────────────────────────────────────────────
# 2. MiniFASNet-V2 PAD (Apache-2.0) — minivision-ai/Silent-Face-Anti-Spoofing
# ─────────────────────────────────────────────────────────────────────
step "Cloning minivision-ai/Silent-Face-Anti-Spoofing (Apache-2.0)"
if [ ! -d "$WORK/SilentFAS" ]; then
  git clone --depth 1 https://github.com/minivision-ai/Silent-Face-Anti-Spoofing.git "$WORK/SilentFAS"
fi
cp "$WORK/SilentFAS/LICENSE" "$LICENSES/MiniFASNet.LICENSE" 2>/dev/null || true

step "Exporting MiniFASNet-V2 → ONNX"
python3 - <<'PY'
import os, sys, torch
work = os.environ.get("WORK") or os.path.expanduser("~/.build/weights")
sys.path.insert(0, os.path.join(work, "SilentFAS"))
from src.model_lib.MiniFASNet import MiniFASNetV2
model = MiniFASNetV2(embedding_size=128, conv6_kernel=(5, 5),
                     drop_p=0.2, num_classes=3, img_channel=3)
ckpt = torch.load(os.path.join(work,
    "SilentFAS/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth"),
    map_location="cpu", weights_only=False)
sd = {k.replace("module.", ""): v for k, v in ckpt.items()}
model.load_state_dict(sd, strict=False)
model.eval()
dummy = torch.zeros(1, 3, 80, 80)
out_path = os.path.join(os.environ["MODELS"], "minifasnet_v2.onnx")
torch.onnx.export(
    model, dummy, out_path,
    input_names=["input"], output_names=["logits"],
    opset_version=13,
)
print("wrote:", out_path)
PY

# ─────────────────────────────────────────────────────────────────────
# SHA-256 manifest
# ─────────────────────────────────────────────────────────────────────
step "Writing SHA-256 manifest"
(cd "$MODELS" && shasum -a 256 *.onnx > SHA256SUMS)
cat "$MODELS/SHA256SUMS"

echo
echo "Done. License notes:"
ls "$LICENSES"
echo
echo "Drop these into src/datalake_face/recognizer.py and liveness.py auto-discovery."
