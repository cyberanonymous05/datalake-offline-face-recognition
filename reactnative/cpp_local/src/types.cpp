#include "datalake_face/types.h"

#include <unordered_map>

namespace datalake_face {

Severity SeverityOf(ReasonCode c) {
  switch (c) {
    case ReasonCode::kNoFace:
    case ReasonCode::kMultipleFaces:
    case ReasonCode::kFaceTooSmall:
    case ReasonCode::kOffCenter:
    case ReasonCode::kExtremePose:
    case ReasonCode::kLowLight:
    case ReasonCode::kOverexposed:
    case ReasonCode::kBlurry:
      return Severity::kRetryable;
    case ReasonCode::kPadBorderlineEscalated:
    case ReasonCode::kOk:
      return Severity::kInformational;
    case ReasonCode::kStaleGallery:
    case ReasonCode::kRuntimeDelegateDrift:
      return Severity::kWarning;
    case ReasonCode::kPadFail:
    case ReasonCode::kLowSimilarity:
    case ReasonCode::kAmbiguousMatch:
    case ReasonCode::kModelLoadFailed:
      return Severity::kFatal;
    case ReasonCode::kBundleExpired:
    case ReasonCode::kBundleSignatureInvalid:
    case ReasonCode::kBundleDeviceMismatch:
    case ReasonCode::kBundleReplay:
      return Severity::kSecurity;
  }
  return Severity::kFatal;
}

const char* ReasonCodeName(ReasonCode c) {
  switch (c) {
    case ReasonCode::kNoFace: return "NO_FACE";
    case ReasonCode::kMultipleFaces: return "MULTIPLE_FACES";
    case ReasonCode::kFaceTooSmall: return "FACE_TOO_SMALL";
    case ReasonCode::kOffCenter: return "OFF_CENTER";
    case ReasonCode::kExtremePose: return "EXTREME_POSE";
    case ReasonCode::kLowLight: return "LOW_LIGHT";
    case ReasonCode::kOverexposed: return "OVEREXPOSED";
    case ReasonCode::kBlurry: return "BLURRY";
    case ReasonCode::kPadBorderlineEscalated: return "PAD_BORDERLINE_ESCALATED";
    case ReasonCode::kPadFail: return "PAD_FAIL";
    case ReasonCode::kLowSimilarity: return "LOW_SIMILARITY";
    case ReasonCode::kAmbiguousMatch: return "AMBIGUOUS_MATCH";
    case ReasonCode::kStaleGallery: return "STALE_GALLERY";
    case ReasonCode::kBundleExpired: return "BUNDLE_EXPIRED";
    case ReasonCode::kBundleSignatureInvalid: return "BUNDLE_SIGNATURE_INVALID";
    case ReasonCode::kBundleDeviceMismatch: return "BUNDLE_DEVICE_MISMATCH";
    case ReasonCode::kBundleReplay: return "BUNDLE_REPLAY";
    case ReasonCode::kModelLoadFailed: return "MODEL_LOAD_FAILED";
    case ReasonCode::kRuntimeDelegateDrift: return "RUNTIME_DELEGATE_DRIFT";
    case ReasonCode::kOk: return "OK";
  }
  return "UNKNOWN";
}

FaceError::FaceError(ReasonCode code, std::string message)
    : code_(code), message_(std::move(message)) {
  what_ = std::string("[") + ReasonCodeName(code_) + "] " + message_;
}

}  // namespace datalake_face
