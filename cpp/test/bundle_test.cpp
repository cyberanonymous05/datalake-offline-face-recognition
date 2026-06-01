// Bundle crypto round-trip + tamper detection test.
//
// Mirrors the most important contracts from tests/test_bundle_crypto.py.
// Built as a standalone executable (returns 0 on success, non-zero on
// failure) so CMake/CTest can run it without GoogleTest.

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sodium.h>

#include "datalake_face/bundle.h"

using namespace datalake_face;
using namespace datalake_face::bundle;

#define CHECK(cond) do { \
  if (!(cond)) { \
    std::fprintf(stderr, "CHECK failed: %s @ %s:%d\n", #cond, __FILE__, __LINE__); \
    std::exit(1); \
  } } while (0)

#define EXPECT_THROW(stmt, expected_code) do { \
  bool caught = false; \
  try { stmt; } \
  catch (const FaceError& e) { \
    caught = true; \
    CHECK(e.code() == (expected_code)); \
  } \
  CHECK(caught); \
} while (0)

namespace {

Embedding RandomEmbedding(std::mt19937& rng) {
  Embedding e{};
  std::normal_distribution<float> N(0.f, 1.f);
  double n2 = 0.0;
  for (auto& x : e) { x = N(rng); n2 += static_cast<double>(x) * x; }
  const float n = static_cast<float>(std::sqrt(n2)) + 1e-12f;
  for (auto& x : e) x /= n;
  return e;
}

struct Fixtures {
  std::array<uint8_t, kEd25519PrivBytes> server_priv;
  std::array<uint8_t, kEd25519PubBytes> server_pub;
  std::array<uint8_t, kX25519PrivBytes> device_priv;
  std::array<uint8_t, kX25519PubBytes> device_pub;
  std::array<uint8_t, kDeviceIdBytes> device_id;
  std::vector<Subject> subjects;
};

Fixtures MakeFixtures(int n = 3) {
  if (sodium_init() < 0) std::abort();
  Fixtures f;
  // Ed25519 server keys.
  crypto_sign_keypair(f.server_pub.data(), f.server_priv.data());
  // X25519 device keys.
  randombytes_buf(f.device_priv.data(), kX25519PrivBytes);
  crypto_scalarmult_base(f.device_pub.data(), f.device_priv.data());
  for (auto& b : f.device_id) b = 0x11;
  std::mt19937 rng(12345);
  for (int i = 0; i < n; ++i) {
    Subject s;
    s.subject_id = std::string("sid-") + std::to_string(i);
    s.embedding = RandomEmbedding(rng);
    f.subjects.push_back(std::move(s));
  }
  return f;
}

float CosineSim(const Embedding& a, const Embedding& b) {
  double s = 0.0;
  for (int i = 0; i < kEmbeddingDim; ++i)
    s += static_cast<double>(a[i]) * b[i];
  return static_cast<float>(s);
}

void TestRoundTrip() {
  auto f = MakeFixtures();
  IssueParams ip{};
  ip.subjects = f.subjects;
  ip.site_id = "SITE-A";
  ip.issued_at = 1000;
  ip.expires_at = 1000 + 86400;
  ip.grace = false;
  ip.device_id = f.device_id;
  ip.device_pubkey = f.device_pub;
  ip.signing_key = f.server_priv;

  std::vector<uint8_t> raw = Issue(ip);
  CHECK(!raw.empty());

  VerifyParams vp{};
  vp.server_pubkey = f.server_pub;
  vp.device_id = f.device_id;
  vp.device_privkey = f.device_priv;
  vp.now = 1100;

  VerifiedBundle out = VerifyAndOpen(raw, vp);
  CHECK(out.header.site_id == "SITE-A");
  CHECK(out.subjects.size() == f.subjects.size());
  for (size_t i = 0; i < f.subjects.size(); ++i) {
    float c = CosineSim(f.subjects[i].embedding, out.subjects[i].embedding);
    CHECK(c > 0.999f);
  }
  std::printf("  TestRoundTrip OK\n");
}

void TestSignatureTamperDetected() {
  auto f = MakeFixtures();
  IssueParams ip{};
  ip.subjects = f.subjects; ip.site_id = "SITE-A";
  ip.issued_at = 1000; ip.expires_at = 100000;
  ip.device_id = f.device_id; ip.device_pubkey = f.device_pub;
  ip.signing_key = f.server_priv;
  std::vector<uint8_t> raw = Issue(ip);
  raw[raw.size() / 2] ^= 0x55;
  VerifyParams vp{};
  vp.server_pubkey = f.server_pub;
  vp.device_id = f.device_id;
  vp.device_privkey = f.device_priv;
  vp.now = 1100;
  EXPECT_THROW(VerifyAndOpen(raw, vp), ReasonCode::kBundleSignatureInvalid);
  std::printf("  TestSignatureTamperDetected OK\n");
}

void TestDeviceMismatch() {
  auto f = MakeFixtures();
  IssueParams ip{};
  ip.subjects = f.subjects; ip.site_id = "SITE-A";
  ip.issued_at = 1000; ip.expires_at = 100000;
  ip.device_id = f.device_id; ip.device_pubkey = f.device_pub;
  ip.signing_key = f.server_priv;
  std::vector<uint8_t> raw = Issue(ip);
  VerifyParams vp{};
  vp.server_pubkey = f.server_pub;
  for (auto& b : vp.device_id) b = 0x22;  // wrong device
  vp.device_privkey = f.device_priv;
  vp.now = 1100;
  EXPECT_THROW(VerifyAndOpen(raw, vp), ReasonCode::kBundleDeviceMismatch);
  std::printf("  TestDeviceMismatch OK\n");
}

void TestReplay() {
  auto f = MakeFixtures();
  IssueParams ip{};
  ip.subjects = f.subjects; ip.site_id = "SITE-A";
  ip.issued_at = 1000; ip.expires_at = 100000;
  ip.device_id = f.device_id; ip.device_pubkey = f.device_pub;
  ip.signing_key = f.server_priv;
  std::vector<uint8_t> raw = Issue(ip);
  VerifyParams vp{};
  vp.server_pubkey = f.server_pub;
  vp.device_id = f.device_id;
  vp.device_privkey = f.device_priv;
  vp.now = 1100;
  vp.highest_seen_issued_at = 2000;  // higher than 1000 → replay
  EXPECT_THROW(VerifyAndOpen(raw, vp), ReasonCode::kBundleReplay);
  std::printf("  TestReplay OK\n");
}

void TestExpired() {
  auto f = MakeFixtures();
  IssueParams ip{};
  ip.subjects = f.subjects; ip.site_id = "SITE-A";
  ip.issued_at = 1000; ip.expires_at = 1200;
  ip.device_id = f.device_id; ip.device_pubkey = f.device_pub;
  ip.signing_key = f.server_priv;
  std::vector<uint8_t> raw = Issue(ip);
  VerifyParams vp{};
  vp.server_pubkey = f.server_pub;
  vp.device_id = f.device_id;
  vp.device_privkey = f.device_priv;
  vp.now = 5000;  // past expiry, no grace
  EXPECT_THROW(VerifyAndOpen(raw, vp), ReasonCode::kBundleExpired);

  // With grace, it should succeed.
  ip.grace = true;
  raw = Issue(ip);
  VerifiedBundle out = VerifyAndOpen(raw, vp);
  CHECK(out.header.grace);
  std::printf("  TestExpired OK\n");
}

}  // namespace

int main() {
  std::printf("datalake_face C++ bundle tests:\n");
  TestRoundTrip();
  TestSignatureTamperDetected();
  TestDeviceMismatch();
  TestReplay();
  TestExpired();
  std::printf("ALL OK\n");
  return 0;
}
