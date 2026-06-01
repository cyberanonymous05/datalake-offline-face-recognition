#!/usr/bin/env python3
"""
INT8-quantize the recognizer ONNX so it fits the mobile size budget.

Dynamic quantization (weights -> int8, activations quantized on the fly)
needs no calibration data and is the right default for a transformer-free
CNN embedder. Produces a ~4x smaller file.

Usage:
    python3 scripts/quantize_recognizer.py \
        --in  models/mobilefacenet_fp32.onnx \
        --out models/mobilefacenet.onnx
"""

from __future__ import annotations

import argparse
import pathlib

from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process


def to_fp16(src: pathlib.Path, dst: pathlib.Path) -> None:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    m = onnx.load(str(src))
    # keep_io_types=True leaves the model's float32 I/O contract intact, so
    # the recognizer wrapper needs no change — only the weights go to fp16.
    onnx.save(convert_float_to_float16(m, keep_io_types=True), str(dst))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--fp16", action="store_true",
                    help="float16 (default is INT8 dynamic). FP16 is ~2x "
                         "smaller than FP32, same speed on CPU, and keeps "
                         "cosine drift < 1e-5 (INT8 dynamic drift ~4e-2).")
    ap.add_argument("--no-preprocess", action="store_true",
                    help="skip the shape-inference/graph-opt pre-process pass")
    args = ap.parse_args()

    src = pathlib.Path(args.src)
    dst = pathlib.Path(args.dst)
    if not src.exists():
        raise SystemExit(f"input not found: {src}")

    if args.fp16:
        to_fp16(src, dst)
    else:
        quant_input = str(src)
        if not args.no_preprocess:
            # ORT's recommended pre-process: symbolic shape inference +
            # graph optimization before dynamic quantization.
            pre = str(dst) + ".pre.onnx"
            quant_pre_process(input_model_path=str(src), output_model_path=pre)
            quant_input = pre
        quantize_dynamic(
            model_input=quant_input,
            model_output=str(dst),
            weight_type=QuantType.QInt8,
        )
        if quant_input != str(src):
            pathlib.Path(quant_input).unlink(missing_ok=True)

    before = src.stat().st_size / (1024 * 1024)
    after = dst.stat().st_size / (1024 * 1024)
    print(f"{src.name}: {before:.2f} MB  ->  {dst.name}: {after:.2f} MB "
          f"({before / after:.1f}x smaller)")


if __name__ == "__main__":
    main()
