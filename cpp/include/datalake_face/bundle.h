// Signed gallery bundle — server-side issuer + SDK-side verifier.
// Mirrors src/datalake_face/bundle.py byte-for-byte on the wire.

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "datalake_face/types.h"

namespace datalake_face::bundle {

constexpr int kBundleVersion = 1;
// kEmbeddingDim lives in datalake_face/types.h; do not redefine here.
constexpr int kSigBytes = 64;
constexpr int kNonceBytes = 12;
constexpr int kEd25519PubBytes = 32;
constexpr int kEd25519PrivBytes = 64;
constexpr int kX25519PubBytes = 32;
constexpr int kX25519PrivBytes = 32;
constexpr int kDeviceIdBytes = 32;
constexpr int kBundleIdBytes = 16;
constexpr int kAesKeyBytes = 32;
constexpr int kSealedBoxOverhead = 48;  // libsodium sealed-box overhead

struct Subject {
  std::string subject_id;
  Embedding embedding;
};

struct Header {
  uint8_t version;
  std::array<uint8_t, kBundleIdBytes> bundle_id;
  std::array<uint8_t, kDeviceIdBytes> device_id;
  std::string site_id;
  int64_t issued_at;
  int64_t expires_at;
  bool grace;
  uint32_t subject_count;
};

struct VerifiedBundle {
  Header header;
  std::vector<Subject> subjects;
};

struct IssueParams {
  std::vector<Subject> subjects;
  std::string site_id;
  int64_t issued_at;
  int64_t expires_at;
  bool grace;
  std::array<uint8_t, kDeviceIdBytes> device_id;
  std::array<uint8_t, kX25519PubBytes> device_pubkey;
  std::array<uint8_t, kEd25519PrivBytes> signing_key;  // libsodium Ed25519 sk
  std::optional<std::array<uint8_t, kBundleIdBytes>> bundle_id;
};

// Issue a fresh bundle. Returns the serialized blob.
std::vector<uint8_t> Issue(const IssueParams& p);

struct VerifyParams {
  std::array<uint8_t, kEd25519PubBytes> server_pubkey;
  std::array<uint8_t, kDeviceIdBytes> device_id;
  std::array<uint8_t, kX25519PrivBytes> device_privkey;
  int64_t now;
  std::optional<int64_t> highest_seen_issued_at;
};

// Verify signature, device binding, expiry, replay; decrypt; return.
// Throws FaceError on any violation.
VerifiedBundle VerifyAndOpen(const std::vector<uint8_t>& raw,
                             const VerifyParams& p);

}  // namespace datalake_face::bundle
