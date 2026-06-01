// ONNX Runtime C++ implementation of the face recognizer.
// See recognizer.h. Equivalent to src/datalake_face/recognizer.py.

#include "datalake_face/recognizer.h"

#include <onnxruntime_cxx_api.h>
#if defined(DLF_ORT_NNAPI)
#include <nnapi_provider_factory.h>
#endif
#if defined(DLF_ORT_COREML)
#include <coreml_provider_factory.h>
#endif

#include <cmath>
#include <stdexcept>
#include <vector>

namespace datalake_face {

namespace {
constexpr int kS = 112;
constexpr float kMean = 127.5f;
constexpr float kStd = 127.5f;
}  // namespace

struct Recognizer::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "dlf"};
    Ort::SessionOptions opts;
    std::unique_ptr<Ort::Session> session;
    std::string input_name;
    std::string output_name;
    Ort::AllocatorWithDefaultOptions alloc;

    explicit Impl(const std::string& model_path) {
        opts.SetIntraOpNumThreads(2);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        // Mobile EPs are registered behind build flags. Registration is
        // NON-FATAL: if the device/EP can't take the graph we silently
        // fall back to the always-available CPU EP, so the recognizer
        // runs everywhere (just slower without the accelerator).
#if defined(DLF_ORT_NNAPI)
        try {
            uint32_t nnapi_flags = 0;  // Android: NNAPI (NPU/DSP/GPU)
            Ort::ThrowOnError(
                OrtSessionOptionsAppendExecutionProvider_Nnapi(opts, nnapi_flags));
        } catch (const std::exception&) { /* CPU fallback */ }
#endif
#if defined(DLF_ORT_COREML)
        try {
            Ort::ThrowOnError(                       // iOS: Core ML (ANE)
                OrtSessionOptionsAppendExecutionProvider_CoreML(opts, 0));
        } catch (const std::exception&) { /* CPU fallback */ }
#endif
        session = std::make_unique<Ort::Session>(
            env, model_path.c_str(), opts);

        Ort::AllocatedStringPtr in =
            session->GetInputNameAllocated(0, alloc);
        Ort::AllocatedStringPtr out =
            session->GetOutputNameAllocated(0, alloc);
        input_name = in.get();
        output_name = out.get();
    }
};

Recognizer::Recognizer(const std::string& model_path)
    : impl_(std::make_unique<Impl>(model_path)) {}
Recognizer::~Recognizer() = default;
Recognizer::Recognizer(Recognizer&&) noexcept = default;
Recognizer& Recognizer::operator=(Recognizer&&) noexcept = default;

Embedding Recognizer::Embed(const uint8_t* bgr) const {
    // BGR uint8 HWC -> RGB float NCHW, (x-127.5)/127.5. Matches the
    // Python wrapper (channel_order="rgb").
    std::vector<float> input(static_cast<size_t>(3) * kS * kS);
    for (int y = 0; y < kS; ++y) {
        for (int x = 0; x < kS; ++x) {
            const uint8_t* px = bgr + (static_cast<size_t>(y) * kS + x) * 3;
            float b = px[0], g = px[1], r = px[2];
            // NCHW, RGB order: plane 0=R, 1=G, 2=B.
            size_t hw = static_cast<size_t>(y) * kS + x;
            input[0 * kS * kS + hw] = (r - kMean) / kStd;
            input[1 * kS * kS + hw] = (g - kMean) / kStd;
            input[2 * kS * kS + hw] = (b - kMean) / kStd;
        }
    }

    const int64_t shape[4] = {1, 3, kS, kS};
    Ort::MemoryInfo mem =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
        mem, input.data(), input.size(), shape, 4);

    const char* in_names[] = {impl_->input_name.c_str()};
    const char* out_names[] = {impl_->output_name.c_str()};
    auto outputs = impl_->session->Run(
        Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);

    const float* vec = outputs[0].GetTensorData<float>();
    size_t n = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    if (n != static_cast<size_t>(kEmbeddingDim)) {
        throw std::runtime_error("recognizer: unexpected embedding dim");
    }
    Embedding emb{};
    double norm = 0.0;
    for (int i = 0; i < kEmbeddingDim; ++i) { emb[i] = vec[i]; norm += double(vec[i]) * vec[i]; }
    float inv = 1.0f / (std::sqrt(static_cast<float>(norm)) + 1e-12f);
    for (int i = 0; i < kEmbeddingDim; ++i) emb[i] *= inv;
    return emb;
}

float CosineSimilarity(const Embedding& a, const Embedding& b) {
    float s = 0.0f;
    for (int i = 0; i < kEmbeddingDim; ++i) s += a[i] * b[i];
    if (s > 1.0f) s = 1.0f;
    if (s < -1.0f) s = -1.0f;
    return s;
}

}  // namespace datalake_face
