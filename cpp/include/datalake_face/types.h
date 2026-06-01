// DTOs and enums — 1:1 with src/datalake_face/types.py.
//
// This header is the boundary every host shim (JNI, Obj-C++, Pigeon) and
// every internal module sees. Keep it free of implementation details.

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace datalake_face {

enum class Severity {
  kRetryable,
  kInformational,
  kWarning,
  kFatal,
  kSecurity,
};

enum class ReasonCode {
  kNoFace, kMultipleFaces, kFaceTooSmall, kOffCenter, kExtremePose,
  kLowLight, kOverexposed, kBlurry,
  kPadBorderlineEscalated, kPadFail,
  kLowSimilarity, kAmbiguousMatch,
  kStaleGallery,
  kBundleExpired, kBundleSignatureInvalid, kBundleDeviceMismatch, kBundleReplay,
  kModelLoadFailed, kRuntimeDelegateDrift,
  kOk,
};

Severity SeverityOf(ReasonCode c);
const char* ReasonCodeName(ReasonCode c);

enum class LivenessMode { kPassive, kActive, kHybrid };
enum class VerifyPolicy { kStandard, kStrict, kLoose };
enum class IdentifyPolicy { kStandard, kStrict, kLoose };

// Pixel buffer is BGR uint8 in row-major layout. Host shims normalize
// YUV → BGR before invoking the pipeline.
struct FaceFrame {
  const uint8_t* pixels;
  int width;
  int height;
  int row_stride;            // bytes per row; usually width*3
  int64_t timestamp_ms;
  int rotation;              // 0/90/180/270 (applied by pipeline)
};

constexpr int kEmbeddingDim = 512;
using Embedding = std::array<float, kEmbeddingDim>;

struct Template {
  Embedding embedding;
  float quality_score;
  std::string sdk_version;
  int32_t model_version;
};

struct VerifyResult {
  bool match;
  float score;
  LivenessMode liveness_mode;
  float liveness_score;
  float quality_score;
  std::vector<ReasonCode> reason_codes;
};

struct IdentifyHit {
  std::string subject_id;
  float score;
};

struct IdentifyResult {
  bool match;
  std::vector<IdentifyHit> top_k;
  LivenessMode liveness_mode;
  float liveness_score;
  float quality_score;
  std::vector<ReasonCode> reason_codes;
};

struct LivenessResult {
  bool real;
  float score;
  LivenessMode mode;
  std::vector<ReasonCode> reason_codes;
};

// Opaque to host.
struct GalleryBundle {
  std::vector<uint8_t> raw;
};

struct DataInventory {
  int32_t cached_bundles;
  int32_t subjects_cached;
  int32_t tamper_journal_events;
  int64_t storage_bytes;
  std::optional<int64_t> oldest_bundle_issued_at;
};

struct SecurityEvent {
  int64_t timestamp_ms;
  ReasonCode code;
  std::string detail;
};

// Thrown by every API on contract violations / security events.
class FaceError : public std::exception {
 public:
  FaceError(ReasonCode code, std::string message);
  const char* what() const noexcept override { return what_.c_str(); }
  ReasonCode code() const noexcept { return code_; }
  Severity severity() const noexcept { return SeverityOf(code_); }
  const std::string& message() const noexcept { return message_; }
 private:
  ReasonCode code_;
  std::string message_;
  std::string what_;
};

}  // namespace datalake_face
