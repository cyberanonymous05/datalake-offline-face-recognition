// Face recognizer — ONNX Runtime C++ implementation.
//
// Loads an ArcFace-family ONNX model (the shipped FP16
// models/mobilefacenet.onnx) and turns a 112x112 aligned BGR crop into a
// 512-d L2-normalized embedding. Byte-for-byte equivalent to the Python
// reference ONNXRecognizer (RGB, (x-127.5)/127.5, NCHW, L2-normalize) —
// verified by cpp/test/recognizer_test.cpp against a Python embedding.
//
// The same source compiles on Android (onnxruntime-android, NNAPI EP)
// and iOS (onnxruntime-objc, Core ML EP) — only the EP registration
// differs, behind DLF_ORT_NNAPI / DLF_ORT_COREML compile flags.

#pragma once

#include "datalake_face/types.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace datalake_face {

class Recognizer {
public:
    // Load the model at `model_path`. Throws std::runtime_error on failure.
    explicit Recognizer(const std::string& model_path);
    ~Recognizer();

    Recognizer(Recognizer&&) noexcept;
    Recognizer& operator=(Recognizer&&) noexcept;
    Recognizer(const Recognizer&) = delete;
    Recognizer& operator=(const Recognizer&) = delete;

    // Embed a 112x112x3 BGR uint8 crop (row-major, HWC). Returns a 512-d
    // L2-normalized embedding. `bgr` must point to 112*112*3 bytes.
    Embedding Embed(const uint8_t* bgr) const;

    int input_size() const { return 112; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Cosine similarity of two L2-normalized embeddings (== dot product).
float CosineSimilarity(const Embedding& a, const Embedding& b);

}  // namespace datalake_face
