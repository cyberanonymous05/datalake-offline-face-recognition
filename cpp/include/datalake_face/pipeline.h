// Full on-device recognition pipeline: detect -> align -> embed -> match.
//
// Self-contained C++ (ONNX Runtime only — no OpenCV): YuNet detection
// (stride-8/16/32 decode, verified against cv2.FaceDetectorYN), a
// least-squares 5-point similarity alignment to the ArcFace template
// (matches cv2.estimateAffinePartial2D) + bilinear warp to 112x112, and
// the MobileFaceNet recognizer. Holds an in-memory enrolment gallery.
//
// Inputs are raw BGR uint8 pixels (the host decodes the JPEG); a photo
// crosses the bridge once, so the array cost is negligible.

#pragma once

#include "datalake_face/recognizer.h"
#include "datalake_face/types.h"

#include <memory>
#include <string>
#include <vector>

namespace datalake_face {

struct DetectedFace {
    float x, y, w, h, score;
    float landmarks[10];   // 5 (x,y): left-eye, right-eye, nose, l-mouth, r-mouth
};

struct IdentifyResultC {
    bool match;
    std::string name;
    float score;
    float second;          // runner-up score (margin = score - second)
};

// Single-frame liveness probe: cheap pose/expression read derived from
// YuNet's 5 landmarks. No new model weight.
//   yaw   in roughly [-1, 1], 0 = facing camera, +/- = head turned
//   smile in roughly [0.30, 0.65], baseline ~0.40, smiling ~0.55+
//   iod   = inter-ocular distance in pixels (proxy for face size)
// The host issues an active challenge: capture two frames, accept if
// the *delta* exceeds a threshold (real face moves; photo / screen
// does not).
struct ProbeResult {
    bool face;
    float x, y, w, h;
    float yaw;
    float smile;
    float iod;
};

class Pipeline {
public:
    // Loads YuNet (<model_dir>/face_detection_yunet_2023mar.onnx) and the
    // recognizer (<model_dir>/mobilefacenet.onnx). Throws on failure.
    explicit Pipeline(const std::string& model_dir);
    ~Pipeline();

    // Detect the largest face in a BGR uint8 image (row-major, w*h*3).
    // Returns false if no face passes the score threshold.
    bool DetectLargest(const uint8_t* bgr, int w, int h, DetectedFace& out) const;

    // Detect -> align -> embed the largest face. Returns false if none.
    bool Embed(const uint8_t* bgr, int w, int h, Embedding& out) const;

    // Enrol: pool this image's embedding into the named template
    // (averaged + renormalized, like api.enroll()). Returns false if no face.
    bool Enroll(const uint8_t* bgr, int w, int h, const std::string& name);

    // 1:N identify against the enrolled gallery. tau / margin gate.
    IdentifyResultC Identify(const uint8_t* bgr, int w, int h,
                             float tau = 0.40f, float margin = 0.08f) const;

    // Cheap landmark-derived liveness probe. Returns false (face=false)
    // if no face was detected; otherwise populates yaw / smile / iod
    // from the existing YuNet landmarks at no extra inference cost.
    bool Probe(const uint8_t* bgr, int w, int h, ProbeResult& out) const;

    int gallery_size() const;
    void clear_gallery();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace datalake_face
