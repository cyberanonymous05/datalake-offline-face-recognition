// Bundle issuer + verifier — wire-compatible with src/datalake_face/bundle.py.
//
// Crypto:
//   Signature   Ed25519                  (libsodium crypto_sign_detached)
//   Key wrap    X25519 sealed-box        (libsodium crypto_box_seal)
//   Encryption  AES-256-GCM              (OpenSSL EVP)
//   CBOR        canonical (RFC 8949 §4.2.3)  (vendored tinycbor_minimal)

#include "datalake_face/bundle.h"

#include <openssl/evp.h>
#include <openssl/rand.h>
#include <sodium.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

#include "tinycbor_minimal.h"

namespace datalake_face::bundle {

namespace {

void EnsureSodium() {
  static bool inited = []() {
    if (sodium_init() < 0) throw std::runtime_error("sodium_init failed");
    return true;
  }();
  (void)inited;
}

// ─────────────────────────────────────────────────────────────────────
// Embedding quantization
// ─────────────────────────────────────────────────────────────────────

struct QuantOut {
  std::vector<std::vector<uint8_t>> qbytes;
  float scale;
};

QuantOut QuantizeEmbeddings(const std::vector<Subject>& subjects) {
  float maxabs = 1e-12f;
  for (const auto& s : subjects)
    for (float x : s.embedding) maxabs = std::max(maxabs, std::abs(x));
  const float scale = 127.0f / maxabs;
  QuantOut out;
  out.scale = scale;
  out.qbytes.reserve(subjects.size());
  for (const auto& s : subjects) {
    std::vector<uint8_t> row(kEmbeddingDim);
    for (int i = 0; i < kEmbeddingDim; ++i) {
      float v = s.embedding[i] * scale;
      if (v > 127.f) v = 127.f;
      if (v < -127.f) v = -127.f;
      int8_t q = static_cast<int8_t>(std::lround(v));
      row[i] = static_cast<uint8_t>(q);
    }
    out.qbytes.push_back(std::move(row));
  }
  return out;
}

Embedding DequantizeEmbedding(const std::vector<uint8_t>& qbytes, float scale) {
  Embedding e{};
  double norm2 = 0.0;
  const float inv = 1.0f / std::max(scale, 1e-12f);
  for (int i = 0; i < kEmbeddingDim; ++i) {
    int8_t q = static_cast<int8_t>(qbytes[i]);
    float v = static_cast<float>(q) * inv;
    e[i] = v;
    norm2 += static_cast<double>(v) * v;
  }
  const float n = static_cast<float>(std::sqrt(norm2)) + 1e-12f;
  for (int i = 0; i < kEmbeddingDim; ++i) e[i] /= n;
  return e;
}

// ─────────────────────────────────────────────────────────────────────
// Header encode / decode (canonical CBOR)
// ─────────────────────────────────────────────────────────────────────

dlf::cbor::Value HeaderToCbor(const Header& h) {
  using V = dlf::cbor::Value;
  std::vector<std::pair<V, V>> kv;
  kv.emplace_back(V::T("version"), V::U(h.version));
  kv.emplace_back(V::T("bundleId"), V::B({h.bundle_id.begin(), h.bundle_id.end()}));
  kv.emplace_back(V::T("deviceId"), V::B({h.device_id.begin(), h.device_id.end()}));
  kv.emplace_back(V::T("siteId"), V::T(h.site_id));
  kv.emplace_back(V::T("issuedAt"), V::I(h.issued_at));
  kv.emplace_back(V::T("expiresAt"), V::I(h.expires_at));
  kv.emplace_back(V::T("grace"), V::Bool(h.grace));
  kv.emplace_back(V::T("subjectCount"), V::U(h.subject_count));
  return V::M(std::move(kv));
}

Header HeaderFromCbor(const dlf::cbor::Value& v) {
  Header h{};
  auto need = [&](const char* k) {
    const auto* x = v.lookup(k);
    if (!x) throw FaceError(ReasonCode::kBundleSignatureInvalid,
                            std::string("header missing field: ") + k);
    return x;
  };
  h.version = static_cast<uint8_t>(need("version")->as_u());
  {
    const auto& b = need("bundleId")->as_bytes();
    if (b.size() != kBundleIdBytes)
      throw FaceError(ReasonCode::kBundleSignatureInvalid, "bundleId size");
    std::copy(b.begin(), b.end(), h.bundle_id.begin());
  }
  {
    const auto& b = need("deviceId")->as_bytes();
    if (b.size() != kDeviceIdBytes)
      throw FaceError(ReasonCode::kBundleSignatureInvalid, "deviceId size");
    std::copy(b.begin(), b.end(), h.device_id.begin());
  }
  h.site_id = need("siteId")->as_text();
  h.issued_at = need("issuedAt")->as_i();
  h.expires_at = need("expiresAt")->as_i();
  h.grace = need("grace")->as_bool();
  h.subject_count = static_cast<uint32_t>(need("subjectCount")->as_u());
  return h;
}

// ─────────────────────────────────────────────────────────────────────
// signed_bytes = header_cbor || "|" || wrappedKey || "|" || ciphertext || "|" || nonce
// (matches src/datalake_face/bundle.py _signed_bytes)
// ─────────────────────────────────────────────────────────────────────

std::vector<uint8_t> SignedBytes(const std::vector<uint8_t>& header_cbor,
                                 const std::vector<uint8_t>& wrapped_key,
                                 const std::vector<uint8_t>& ciphertext,
                                 const std::vector<uint8_t>& nonce) {
  std::vector<uint8_t> out;
  out.reserve(header_cbor.size() + wrapped_key.size() + ciphertext.size()
              + nonce.size() + 3);
  out.insert(out.end(), header_cbor.begin(), header_cbor.end());
  out.push_back('|');
  out.insert(out.end(), wrapped_key.begin(), wrapped_key.end());
  out.push_back('|');
  out.insert(out.end(), ciphertext.begin(), ciphertext.end());
  out.push_back('|');
  out.insert(out.end(), nonce.begin(), nonce.end());
  return out;
}

// ─────────────────────────────────────────────────────────────────────
// AES-256-GCM via OpenSSL
// ─────────────────────────────────────────────────────────────────────

constexpr int kGcmTagBytes = 16;

std::vector<uint8_t> AesGcmEncrypt(const uint8_t key[kAesKeyBytes],
                                   const uint8_t nonce[kNonceBytes],
                                   const std::vector<uint8_t>& plaintext) {
  EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
  if (!ctx) throw std::runtime_error("EVP_CIPHER_CTX_new");
  if (EVP_EncryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) != 1)
    throw std::runtime_error("EncryptInit");
  if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, kNonceBytes, nullptr) != 1)
    throw std::runtime_error("set IV len");
  if (EVP_EncryptInit_ex(ctx, nullptr, nullptr, key, nonce) != 1)
    throw std::runtime_error("EncryptInit key");

  std::vector<uint8_t> ct(plaintext.size() + kGcmTagBytes);
  int len = 0, total = 0;
  if (EVP_EncryptUpdate(ctx, ct.data(), &len,
                        plaintext.data(),
                        static_cast<int>(plaintext.size())) != 1)
    throw std::runtime_error("EncryptUpdate");
  total = len;
  if (EVP_EncryptFinal_ex(ctx, ct.data() + total, &len) != 1)
    throw std::runtime_error("EncryptFinal");
  total += len;
  if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, kGcmTagBytes,
                          ct.data() + total) != 1)
    throw std::runtime_error("GET_TAG");
  total += kGcmTagBytes;
  ct.resize(total);
  EVP_CIPHER_CTX_free(ctx);
  return ct;
}

std::vector<uint8_t> AesGcmDecrypt(const uint8_t key[kAesKeyBytes],
                                   const uint8_t nonce[kNonceBytes],
                                   const std::vector<uint8_t>& ciphertext) {
  if (ciphertext.size() < static_cast<size_t>(kGcmTagBytes))
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "ciphertext too short");
  EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
  if (!ctx) throw std::runtime_error("EVP_CIPHER_CTX_new");
  if (EVP_DecryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) != 1)
    throw std::runtime_error("DecryptInit");
  if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, kNonceBytes, nullptr) != 1)
    throw std::runtime_error("set IV len");
  if (EVP_DecryptInit_ex(ctx, nullptr, nullptr, key, nonce) != 1)
    throw std::runtime_error("DecryptInit key");

  const size_t body_len = ciphertext.size() - kGcmTagBytes;
  std::vector<uint8_t> pt(body_len);
  int len = 0, total = 0;
  if (EVP_DecryptUpdate(ctx, pt.data(), &len, ciphertext.data(),
                        static_cast<int>(body_len)) != 1) {
    EVP_CIPHER_CTX_free(ctx);
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "DecryptUpdate");
  }
  total = len;
  // Tag is the last 16 bytes.
  std::vector<uint8_t> tag(ciphertext.end() - kGcmTagBytes, ciphertext.end());
  if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, kGcmTagBytes,
                          tag.data()) != 1) {
    EVP_CIPHER_CTX_free(ctx);
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "SET_TAG");
  }
  int ok = EVP_DecryptFinal_ex(ctx, pt.data() + total, &len);
  EVP_CIPHER_CTX_free(ctx);
  if (ok != 1)
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "GCM auth failed");
  total += len;
  pt.resize(total);
  return pt;
}

}  // namespace

// ─────────────────────────────────────────────────────────────────────
// Issue (server-side)
// ─────────────────────────────────────────────────────────────────────

std::vector<uint8_t> Issue(const IssueParams& p) {
  EnsureSodium();
  using V = dlf::cbor::Value;

  // 1. Quantize embeddings.
  QuantOut q = QuantizeEmbeddings(p.subjects);

  // 2. Build CBOR plaintext (array of {sid, emb, scale}).
  std::vector<V> arr;
  arr.reserve(p.subjects.size());
  for (size_t i = 0; i < p.subjects.size(); ++i) {
    std::vector<std::pair<V, V>> kv;
    kv.emplace_back(V::T("sid"), V::T(p.subjects[i].subject_id));
    kv.emplace_back(V::T("emb"),
                    V::B({q.qbytes[i].begin(), q.qbytes[i].end()}));
    kv.emplace_back(V::T("scale"), V::F(q.scale));
    arr.push_back(V::M(std::move(kv)));
  }
  std::vector<uint8_t> plaintext = dlf::cbor::Encode(V::A(std::move(arr)));

  // 3. Random AES key + nonce.
  uint8_t aes_key[kAesKeyBytes];
  uint8_t nonce[kNonceBytes];
  if (RAND_bytes(aes_key, kAesKeyBytes) != 1) throw std::runtime_error("RAND_bytes key");
  if (RAND_bytes(nonce, kNonceBytes) != 1) throw std::runtime_error("RAND_bytes nonce");
  std::vector<uint8_t> ciphertext = AesGcmEncrypt(aes_key, nonce, plaintext);

  // 4. Sealed-box wrap the AES key to the device pubkey.
  std::vector<uint8_t> wrapped(kAesKeyBytes + kSealedBoxOverhead);
  if (crypto_box_seal(wrapped.data(), aes_key, kAesKeyBytes,
                      p.device_pubkey.data()) != 0)
    throw std::runtime_error("crypto_box_seal");
  // Wipe AES key from RAM.
  sodium_memzero(aes_key, sizeof(aes_key));

  // 5. Build header.
  std::array<uint8_t, kBundleIdBytes> bid{};
  if (p.bundle_id) {
    bid = *p.bundle_id;
  } else {
    if (RAND_bytes(bid.data(), bid.size()) != 1)
      throw std::runtime_error("RAND_bytes bid");
  }
  Header h{};
  h.version = kBundleVersion;
  h.bundle_id = bid;
  h.device_id = p.device_id;
  h.site_id = p.site_id;
  h.issued_at = p.issued_at;
  h.expires_at = p.expires_at;
  h.grace = p.grace;
  h.subject_count = static_cast<uint32_t>(p.subjects.size());
  std::vector<uint8_t> header_cbor = dlf::cbor::Encode(HeaderToCbor(h));

  // 6. Sign.
  std::vector<uint8_t> nonce_vec(nonce, nonce + kNonceBytes);
  std::vector<uint8_t> signed_bytes =
      SignedBytes(header_cbor, wrapped, ciphertext, nonce_vec);
  std::array<uint8_t, kSigBytes> sig{};
  unsigned long long siglen = 0;
  if (crypto_sign_detached(sig.data(), &siglen,
                           signed_bytes.data(), signed_bytes.size(),
                           p.signing_key.data()) != 0)
    throw std::runtime_error("crypto_sign_detached");

  // 7. Assemble outer CBOR map.
  std::vector<std::pair<V, V>> outer;
  outer.emplace_back(V::T("header"), HeaderToCbor(h));
  outer.emplace_back(V::T("wrappedKey"), V::B(wrapped));
  outer.emplace_back(V::T("ciphertext"), V::B(ciphertext));
  outer.emplace_back(V::T("nonce"), V::B(nonce_vec));
  outer.emplace_back(V::T("signature"),
                     V::B({sig.begin(), sig.end()}));
  return dlf::cbor::Encode(V::M(std::move(outer)));
}

// ─────────────────────────────────────────────────────────────────────
// VerifyAndOpen (SDK-side)
// ─────────────────────────────────────────────────────────────────────

VerifiedBundle VerifyAndOpen(const std::vector<uint8_t>& raw,
                             const VerifyParams& p) {
  EnsureSodium();
  dlf::cbor::Value obj = [&] {
    try { return dlf::cbor::Decode(raw); }
    catch (const std::exception&) {
      throw FaceError(ReasonCode::kBundleSignatureInvalid, "malformed CBOR");
    }
  }();

  auto req = [&](const char* k) {
    const auto* x = obj.lookup(k);
    if (!x) throw FaceError(ReasonCode::kBundleSignatureInvalid,
                            std::string("missing ") + k);
    return x;
  };
  const auto& header_v = *req("header");
  const auto& wrapped = req("wrappedKey")->as_bytes();
  const auto& ciphertext = req("ciphertext")->as_bytes();
  const auto& nonce = req("nonce")->as_bytes();
  const auto& signature = req("signature")->as_bytes();

  if (signature.size() != kSigBytes)
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "sig size");
  if (nonce.size() != kNonceBytes)
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "nonce size");

  // 1. Signature.
  std::vector<uint8_t> header_cbor = dlf::cbor::Encode(header_v);
  std::vector<uint8_t> signed_bytes =
      SignedBytes(header_cbor, wrapped, ciphertext, nonce);
  if (crypto_sign_verify_detached(signature.data(),
                                  signed_bytes.data(), signed_bytes.size(),
                                  p.server_pubkey.data()) != 0)
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "Ed25519 verify failed");

  Header header = HeaderFromCbor(header_v);

  // 2. Device binding.
  if (header.device_id != p.device_id)
    throw FaceError(ReasonCode::kBundleDeviceMismatch, "deviceId mismatch");

  // 3. Replay (monotonic issuedAt per siteId).
  if (p.highest_seen_issued_at &&
      header.issued_at < *p.highest_seen_issued_at)
    throw FaceError(ReasonCode::kBundleReplay, "issuedAt below HWM");

  // 4. Expiry.
  if (p.now > header.expires_at && !header.grace)
    throw FaceError(ReasonCode::kBundleExpired, "past expiresAt");

  // 5. Unwrap AES key (sealed-box).
  if (wrapped.size() != kAesKeyBytes + kSealedBoxOverhead)
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "wrappedKey size");
  // For sealed-box open we need the recipient's pubkey too.
  std::array<uint8_t, kX25519PubBytes> dev_pub{};
  if (crypto_scalarmult_base(dev_pub.data(), p.device_privkey.data()) != 0)
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "scalarmult_base");
  uint8_t aes_key[kAesKeyBytes];
  if (crypto_box_seal_open(aes_key, wrapped.data(), wrapped.size(),
                           dev_pub.data(), p.device_privkey.data()) != 0)
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "wrappedKey decrypt");

  // 6. Decrypt payload.
  std::vector<uint8_t> plaintext;
  try {
    plaintext = AesGcmDecrypt(aes_key, nonce.data(), ciphertext);
  } catch (...) {
    sodium_memzero(aes_key, sizeof(aes_key));
    throw;
  }
  sodium_memzero(aes_key, sizeof(aes_key));

  // 7. Decode subject array.
  dlf::cbor::Value payload = dlf::cbor::Decode(plaintext);
  if (payload.kind() != dlf::cbor::Value::Kind::kArray)
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "payload not array");
  std::vector<Subject> subjects;
  subjects.reserve(payload.as_array().size());
  for (const auto& rec : payload.as_array()) {
    const auto* sid = rec.lookup("sid");
    const auto* emb = rec.lookup("emb");
    const auto* scl = rec.lookup("scale");
    if (!sid || !emb || !scl)
      throw FaceError(ReasonCode::kBundleSignatureInvalid, "subject field missing");
    if (emb->as_bytes().size() != kEmbeddingDim)
      throw FaceError(ReasonCode::kBundleSignatureInvalid, "embedding size");
    Subject s;
    s.subject_id = sid->as_text();
    s.embedding = DequantizeEmbedding(emb->as_bytes(), scl->as_float());
    subjects.push_back(std::move(s));
  }
  if (subjects.size() != header.subject_count)
    throw FaceError(ReasonCode::kBundleSignatureInvalid, "subjectCount mismatch");

  return VerifiedBundle{header, std::move(subjects)};
}

}  // namespace datalake_face::bundle
