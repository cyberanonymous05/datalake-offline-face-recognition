// Full recognition pipeline implementation. See pipeline.h.

#include "datalake_face/pipeline.h"

#include <onnxruntime_cxx_api.h>
#if defined(DLF_ORT_NNAPI)
#include <nnapi_provider_factory.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datalake_face {

namespace {

constexpr int kYuNetSize = 640;
constexpr float kScoreThresh = 0.6f;

// ArcFace 5-point reference template (112x112), matches geometry.py.
const float kRef[5][2] = {
    {38.2946f, 51.6963f}, {73.5318f, 51.5014f}, {56.0252f, 71.7366f},
    {41.5493f, 92.3655f}, {70.7299f, 92.2041f},
};

// Bilinear sample a BGR uint8 image at (fx, fy), clamped to edges.
inline void sampleBGR(const uint8_t* img, int w, int h, float fx, float fy,
                      uint8_t out[3]) {
    if (fx < 0) fx = 0; if (fy < 0) fy = 0;
    if (fx > w - 1) fx = w - 1.0f; if (fy > h - 1) fy = h - 1.0f;
    int x0 = (int)fx, y0 = (int)fy;
    int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    float ax = fx - x0, ay = fy - y0;
    for (int c = 0; c < 3; ++c) {
        float v00 = img[(y0 * w + x0) * 3 + c], v01 = img[(y0 * w + x1) * 3 + c];
        float v10 = img[(y1 * w + x0) * 3 + c], v11 = img[(y1 * w + x1) * 3 + c];
        float top = v00 + ax * (v01 - v00), bot = v10 + ax * (v11 - v10);
        out[c] = (uint8_t)std::lround(top + ay * (bot - top));
    }
}

// Least-squares 5-point similarity transform src->dst (a,-b,tx ; b,a,ty),
// equivalent to cv2.estimateAffinePartial2D. Solves the 4x4 normal eqs.
void similarityTransform(const float src[5][2], const float dst[5][2],
                         float M[6]) {
    // Unknowns: a, b, tx, ty.  Build A^T A (4x4) and A^T y (4).
    double AtA[4][4] = {{0}}, Aty[4] = {0};
    for (int i = 0; i < 5; ++i) {
        double sx = src[i][0], sy = src[i][1], dx = dst[i][0], dy = dst[i][1];
        // row 1: [sx, -sy, 1, 0] = dx
        double r1[4] = {sx, -sy, 1, 0};
        // row 2: [sy,  sx, 0, 1] = dy
        double r2[4] = {sy, sx, 0, 1};
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) AtA[a][b] += r1[a] * r1[b] + r2[a] * r2[b];
            Aty[a] += r1[a] * dx + r2[a] * dy;
        }
    }
    // Solve 4x4 via Gaussian elimination.
    double m[4][5];
    for (int i = 0; i < 4; ++i) { for (int j = 0; j < 4; ++j) m[i][j] = AtA[i][j]; m[i][4] = Aty[i]; }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        for (int r = col + 1; r < 4; ++r) if (std::fabs(m[r][col]) > std::fabs(m[piv][col])) piv = r;
        for (int j = 0; j < 5; ++j) std::swap(m[col][j], m[piv][j]);
        double d = m[col][col]; if (std::fabs(d) < 1e-12) d = 1e-12;
        for (int j = 0; j < 5; ++j) m[col][j] /= d;
        for (int r = 0; r < 4; ++r) if (r != col) { double f = m[r][col]; for (int j = 0; j < 5; ++j) m[r][j] -= f * m[col][j]; }
    }
    double a = m[0][4], b = m[1][4], tx = m[2][4], ty = m[3][4];
    M[0] = (float)a; M[1] = (float)(-b); M[2] = (float)tx;
    M[3] = (float)b; M[4] = (float)a;    M[5] = (float)ty;
}

// Invert a 2x3 affine.
void invertAffine(const float M[6], float Inv[6]) {
    double det = (double)M[0] * M[4] - (double)M[1] * M[3];
    if (std::fabs(det) < 1e-12) det = 1e-12;
    double id = 1.0 / det;
    Inv[0] = (float)(M[4] * id);  Inv[1] = (float)(-M[1] * id);
    Inv[3] = (float)(-M[3] * id); Inv[4] = (float)(M[0] * id);
    Inv[2] = (float)(-(Inv[0] * M[2] + Inv[1] * M[5]));
    Inv[5] = (float)(-(Inv[3] * M[2] + Inv[4] * M[5]));
}

}  // namespace

struct Pipeline::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "dlf-pipe"};
    Ort::SessionOptions opts;
    std::unique_ptr<Ort::Session> yunet;
    std::string yunet_in;
    std::vector<std::string> yunet_out;
    std::unique_ptr<Recognizer> rec;
    std::map<std::string, std::pair<Embedding, int>> gallery;  // name -> (sum, count)
    Ort::AllocatorWithDefaultOptions alloc;

    explicit Impl(const std::string& model_dir) {
        opts.SetIntraOpNumThreads(2);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        yunet = std::make_unique<Ort::Session>(
            env, (model_dir + "/face_detection_yunet_2023mar.onnx").c_str(), opts);
        yunet_in = yunet->GetInputNameAllocated(0, alloc).get();
        for (size_t i = 0; i < yunet->GetOutputCount(); ++i)
            yunet_out.push_back(yunet->GetOutputNameAllocated(i, alloc).get());
        rec = std::make_unique<Recognizer>(model_dir + "/mobilefacenet.onnx");
    }

    const float* out(const std::vector<Ort::Value>& v, const char* name) {
        for (size_t i = 0; i < yunet_out.size(); ++i)
            if (yunet_out[i] == name) return v[i].GetTensorData<float>();
        return nullptr;
    }
};

Pipeline::Pipeline(const std::string& model_dir)
    : impl_(std::make_unique<Impl>(model_dir)) {}
Pipeline::~Pipeline() = default;

bool Pipeline::DetectLargest(const uint8_t* bgr, int w, int h, DetectedFace& best) const {
    // Resize to 640x640 (stretch), BGR float NCHW, no normalization.
    const int S = kYuNetSize;
    std::vector<float> blob((size_t)3 * S * S);
    float sx = (float)w / S, sy = (float)h / S;
    for (int y = 0; y < S; ++y) {
        for (int x = 0; x < S; ++x) {
            uint8_t px[3];
            sampleBGR(bgr, w, h, x * sx, y * sy, px);
            size_t hw = (size_t)y * S + x;
            blob[0 * S * S + hw] = px[0];  // B
            blob[1 * S * S + hw] = px[1];  // G
            blob[2 * S * S + hw] = px[2];  // R
        }
    }
    const int64_t shape[4] = {1, 3, S, S};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value in = Ort::Value::CreateTensor<float>(mem, blob.data(), blob.size(), shape, 4);
    const char* in_names[] = {impl_->yunet_in.c_str()};
    std::vector<const char*> out_names;
    for (auto& s : impl_->yunet_out) out_names.push_back(s.c_str());
    auto outs = impl_->yunet->Run(Ort::RunOptions{nullptr}, in_names, &in, 1,
                                  out_names.data(), out_names.size());

    bool found = false;
    float bestArea = 0;
    const int strides[3] = {8, 16, 32};
    for (int si = 0; si < 3; ++si) {
        int stride = strides[si];
        int cols = S / stride, n = cols * cols;
        char cb[16], ob[16], bb[16], kb[16];
        std::snprintf(cb, sizeof cb, "cls_%d", stride);
        std::snprintf(ob, sizeof ob, "obj_%d", stride);
        std::snprintf(bb, sizeof bb, "bbox_%d", stride);
        std::snprintf(kb, sizeof kb, "kps_%d", stride);
        const float* cls = impl_->out(outs, cb);
        const float* obj = impl_->out(outs, ob);
        const float* box = impl_->out(outs, bb);
        const float* kps = impl_->out(outs, kb);
        if (!cls || !obj || !box || !kps) continue;
        for (int i = 0; i < n; ++i) {
            float c = cls[i] < 0 ? 0 : cls[i], o = obj[i] < 0 ? 0 : obj[i];
            float score = std::sqrt(c * o);
            if (score < kScoreThresh) continue;
            int col = i % cols, row = i / cols;
            float cx = (col + box[i * 4 + 0]) * stride;
            float cy = (row + box[i * 4 + 1]) * stride;
            float bw = std::exp(box[i * 4 + 2]) * stride;
            float bh = std::exp(box[i * 4 + 3]) * stride;
            float area = (bw * sx) * (bh * sy);
            if (area <= bestArea) continue;
            bestArea = area; found = true;
            best.x = (cx - bw / 2) * sx; best.y = (cy - bh / 2) * sy;
            best.w = bw * sx; best.h = bh * sy; best.score = score;
            for (int k = 0; k < 5; ++k) {
                best.landmarks[2 * k]     = (col + kps[i * 10 + 2 * k])     * stride * sx;
                best.landmarks[2 * k + 1] = (row + kps[i * 10 + 2 * k + 1]) * stride * sy;
            }
        }
    }
    return found;
}

bool Pipeline::Embed(const uint8_t* bgr, int w, int h, Embedding& out) const {
    DetectedFace f;
    if (!DetectLargest(bgr, w, h, f)) return false;
    float src[5][2];
    for (int k = 0; k < 5; ++k) { src[k][0] = f.landmarks[2 * k]; src[k][1] = f.landmarks[2 * k + 1]; }
    float M[6], Inv[6];
    similarityTransform(src, kRef, M);
    invertAffine(M, Inv);
    // Warp to 112x112 BGR.
    std::vector<uint8_t> crop(112 * 112 * 3);
    for (int oy = 0; oy < 112; ++oy) {
        for (int ox = 0; ox < 112; ++ox) {
            float ix = Inv[0] * ox + Inv[1] * oy + Inv[2];
            float iy = Inv[3] * ox + Inv[4] * oy + Inv[5];
            sampleBGR(bgr, w, h, ix, iy, &crop[(oy * 112 + ox) * 3]);
        }
    }
    out = impl_->rec->Embed(crop.data());
    return true;
}

bool Pipeline::Enroll(const uint8_t* bgr, int w, int h, const std::string& name) {
    Embedding e;
    if (!Embed(bgr, w, h, e)) return false;
    auto it = impl_->gallery.find(name);
    if (it == impl_->gallery.end()) {
        impl_->gallery[name] = {e, 1};
    } else {
        for (int i = 0; i < kEmbeddingDim; ++i) it->second.first[i] += e[i];
        it->second.second += 1;
    }
    return true;
}

IdentifyResultC Pipeline::Identify(const uint8_t* bgr, int w, int h,
                                   float tau, float margin) const {
    IdentifyResultC r{false, "", -1.0f, -1.0f};
    Embedding probe;
    if (!Embed(bgr, w, h, probe)) return r;
    for (auto& kv : impl_->gallery) {
        // Normalize the pooled template before comparison.
        Embedding t = kv.second.first;
        double nrm = 0; for (int i = 0; i < kEmbeddingDim; ++i) nrm += (double)t[i] * t[i];
        float inv = 1.0f / (std::sqrt((float)nrm) + 1e-12f);
        float s = 0; for (int i = 0; i < kEmbeddingDim; ++i) s += t[i] * inv * probe[i];
        if (s > r.score) { r.second = r.score; r.score = s; r.name = kv.first; }
        else if (s > r.second) { r.second = s; }
    }
    r.match = (r.score >= tau) && ((r.score - r.second) >= margin || r.second < 0);
    return r;
}

int Pipeline::gallery_size() const { return (int)impl_->gallery.size(); }
void Pipeline::clear_gallery() { impl_->gallery.clear(); }

bool Pipeline::Probe(const uint8_t* bgr, int w, int h, ProbeResult& out) const {
    DetectedFace f;
    out.face = false;
    if (!DetectLargest(bgr, w, h, f)) return false;
    out.face = true;
    out.x = f.x; out.y = f.y; out.w = f.w; out.h = f.h;
    // Landmarks: l-eye(0,1), r-eye(2,3), nose(4,5), l-mouth(6,7), r-mouth(8,9).
    float ex0 = f.landmarks[0], ey0 = f.landmarks[1];
    float ex1 = f.landmarks[2], ey1 = f.landmarks[3];
    float nx  = f.landmarks[4];
    float mx0 = f.landmarks[6], my0 = f.landmarks[7];
    float mx1 = f.landmarks[8], my1 = f.landmarks[9];
    float dx = ex1 - ex0, dy = ey1 - ey0;
    float iod = std::sqrt(dx * dx + dy * dy);
    if (iod < 1e-3f) iod = 1e-3f;
    float eye_mid_x = 0.5f * (ex0 + ex1);
    float mdx = mx1 - mx0, mdy = my1 - my0;
    float mouth = std::sqrt(mdx * mdx + mdy * mdy);
    out.iod   = iod;
    out.smile = mouth / iod;                       // ~0.40 neutral, ~0.55+ smiling
    out.yaw   = (nx - eye_mid_x) / (0.5f * iod);   // ~0 facing, ±0.3+ turned
    return true;
}

}  // namespace datalake_face
