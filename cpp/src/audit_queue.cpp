// Encrypted offline audit queue — mirrors src/datalake_face/audit.py.
//
// Wire-compatible at the SQLite layer: an event enqueued by the Python
// reference can be drained by this code and vice versa, because the
// table schema, AES-256-GCM nonce layout, and JSON event encoding are
// identical.
//
// Same storage scheme as store.cpp: stock SQLite + app-layer AES-GCM
// around each row. The db_key is the 32-byte AES-256-GCM key handed
// in by the host shim (JNI / Obj-C++); it lives only in process memory.

#include "datalake_face/audit.h"

#include <openssl/evp.h>
#include <openssl/rand.h>
#include <sodium.h>
#include <sqlite3.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace datalake_face::audit {

namespace {

constexpr const char* kSchema =
  "CREATE TABLE IF NOT EXISTS audit_queue ("
  "  event_id TEXT PRIMARY KEY,"
  "  ts       INTEGER NOT NULL,"
  "  kind     TEXT NOT NULL,"
  "  blob     BLOB NOT NULL"
  ");"
  "CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_queue(ts);";

// AES-256-GCM with a 12-byte nonce prefixing the ciphertext. Matches
// the Python reference (audit.py) byte-for-byte.
std::vector<uint8_t> Encrypt(const std::vector<uint8_t>& key,
                             const std::string& plaintext) {
  if (key.size() != 32) throw std::runtime_error("db_key must be 32 bytes");
  std::vector<uint8_t> nonce(12);
  if (RAND_bytes(nonce.data(), 12) != 1) throw std::runtime_error("RAND_bytes");

  EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
  if (!ctx) throw std::runtime_error("EVP_CIPHER_CTX_new");
  std::vector<uint8_t> out;
  try {
    if (EVP_EncryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) != 1)
      throw std::runtime_error("EVP_EncryptInit_ex");
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, nullptr) != 1)
      throw std::runtime_error("set ivlen");
    if (EVP_EncryptInit_ex(ctx, nullptr, nullptr, key.data(), nonce.data()) != 1)
      throw std::runtime_error("EVP_EncryptInit_ex key");

    std::vector<uint8_t> ct(plaintext.size());
    int outlen = 0;
    if (EVP_EncryptUpdate(ctx, ct.data(), &outlen,
                          reinterpret_cast<const uint8_t*>(plaintext.data()),
                          static_cast<int>(plaintext.size())) != 1)
      throw std::runtime_error("EVP_EncryptUpdate");
    int total = outlen;
    int finlen = 0;
    if (EVP_EncryptFinal_ex(ctx, ct.data() + total, &finlen) != 1)
      throw std::runtime_error("EVP_EncryptFinal_ex");
    total += finlen;
    ct.resize(total);
    std::vector<uint8_t> tag(16);
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, tag.data()) != 1)
      throw std::runtime_error("get tag");

    // Python's cryptography lib appends the 16-byte tag to the ciphertext.
    // Our wire format: nonce(12) || ciphertext || tag(16).
    out.reserve(12 + ct.size() + 16);
    out.insert(out.end(), nonce.begin(), nonce.end());
    out.insert(out.end(), ct.begin(), ct.end());
    out.insert(out.end(), tag.begin(), tag.end());
  } catch (...) {
    EVP_CIPHER_CTX_free(ctx);
    throw;
  }
  EVP_CIPHER_CTX_free(ctx);
  return out;
}

std::string Decrypt(const std::vector<uint8_t>& key,
                    const uint8_t* blob, size_t blob_len) {
  if (blob_len < 12 + 16) throw std::runtime_error("blob too small");
  const uint8_t* nonce = blob;
  const uint8_t* ct = blob + 12;
  size_t ct_len = blob_len - 12 - 16;
  const uint8_t* tag = blob + 12 + ct_len;

  EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
  if (!ctx) throw std::runtime_error("EVP_CIPHER_CTX_new");
  std::string out;
  try {
    if (EVP_DecryptInit_ex(ctx, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) != 1)
      throw std::runtime_error("EVP_DecryptInit_ex");
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, nullptr) != 1)
      throw std::runtime_error("set ivlen");
    if (EVP_DecryptInit_ex(ctx, nullptr, nullptr, key.data(), nonce) != 1)
      throw std::runtime_error("EVP_DecryptInit_ex key");

    std::vector<uint8_t> pt(ct_len);
    int outlen = 0;
    if (EVP_DecryptUpdate(ctx, pt.data(), &outlen, ct, static_cast<int>(ct_len)) != 1)
      throw std::runtime_error("EVP_DecryptUpdate");
    int total = outlen;
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16,
                            const_cast<uint8_t*>(tag)) != 1)
      throw std::runtime_error("set tag");
    int finlen = 0;
    if (EVP_DecryptFinal_ex(ctx, pt.data() + total, &finlen) != 1)
      throw std::runtime_error("DecryptFinal failed (tampered or wrong key)");
    total += finlen;
    out.assign(reinterpret_cast<const char*>(pt.data()), total);
  } catch (...) {
    EVP_CIPHER_CTX_free(ctx);
    throw;
  }
  EVP_CIPHER_CTX_free(ctx);
  return out;
}

// Minimal JSON serializer/parser for the audit event. The schema is
// fixed (5 fields, two of which are nested objects passed through as
// JSON strings), so we do not pull in a JSON dependency — we emit
// canonical key order and round-trip parse just enough to read it back.
std::string ToJson(const AuditEvent& e) {
  std::string j;
  j.reserve(256 + e.context_json.size() + e.outcome_json.size());
  j += "{\"eventId\":\"";
  j += e.event_id;
  j += "\",\"kind\":\"";
  j += e.kind;
  j += "\",\"timestampMs\":";
  j += std::to_string(e.timestamp_ms);
  j += ",\"context\":";
  j += e.context_json.empty() ? "{}" : e.context_json;
  j += ",\"outcome\":";
  j += e.outcome_json.empty() ? "{}" : e.outcome_json;
  j += "}";
  return j;
}

// Extract the value of a top-level JSON string field. Tolerant of the
// shape produced by Python's json.dumps; not a general parser.
std::string ExtractStr(const std::string& j, const std::string& key) {
  std::string needle = "\"" + key + "\":\"";
  auto pos = j.find(needle);
  if (pos == std::string::npos) return {};
  pos += needle.size();
  auto end = j.find('"', pos);
  if (end == std::string::npos) return {};
  return j.substr(pos, end - pos);
}

int64_t ExtractInt(const std::string& j, const std::string& key) {
  std::string needle = "\"" + key + "\":";
  auto pos = j.find(needle);
  if (pos == std::string::npos) return 0;
  pos += needle.size();
  return std::atoll(j.c_str() + pos);
}

// Extract a top-level JSON object value as raw bytes.
std::string ExtractObj(const std::string& j, const std::string& key) {
  std::string needle = "\"" + key + "\":";
  auto pos = j.find(needle);
  if (pos == std::string::npos) return "{}";
  pos += needle.size();
  if (pos >= j.size() || j[pos] != '{') return "{}";
  int depth = 0;
  for (size_t i = pos; i < j.size(); ++i) {
    if (j[i] == '{') ++depth;
    else if (j[i] == '}') {
      if (--depth == 0) return j.substr(pos, i - pos + 1);
    }
  }
  return "{}";
}

AuditEvent FromJson(const std::string& j) {
  AuditEvent e;
  e.event_id     = ExtractStr(j, "eventId");
  e.kind         = ExtractStr(j, "kind");
  e.timestamp_ms = ExtractInt(j, "timestampMs");
  e.context_json = ExtractObj(j, "context");
  e.outcome_json = ExtractObj(j, "outcome");
  return e;
}

void CheckSqlite(int rc, sqlite3* db, const char* what) {
  if (rc != SQLITE_OK && rc != SQLITE_DONE && rc != SQLITE_ROW) {
    std::string msg = std::string(what) + ": " + sqlite3_errmsg(db);
    throw std::runtime_error(msg);
  }
}

}  // namespace

AuditQueue AuditQueue::Open(const std::string& home,
                            const std::vector<uint8_t>& db_key) {
  if (db_key.size() != 32) throw std::runtime_error("db_key must be 32 bytes");
  AuditQueue q;
  q.db_key_ = db_key;
  sqlite3* db = nullptr;
  std::string path = home + "/datalake_face.db";
  if (sqlite3_open(path.c_str(), &db) != SQLITE_OK)
    throw std::runtime_error(std::string("sqlite_open: ") + sqlite3_errmsg(db));
  char* err = nullptr;
  if (sqlite3_exec(db, kSchema, nullptr, nullptr, &err) != SQLITE_OK) {
    std::string msg = err ? err : "exec";
    sqlite3_free(err);
    sqlite3_close(db);
    throw std::runtime_error("schema: " + msg);
  }
  q.db_ = db;
  return q;
}

AuditQueue::~AuditQueue() {
  if (db_) sqlite3_close(static_cast<sqlite3*>(db_));
}

void AuditQueue::Enqueue(const AuditEvent& event) {
  sqlite3* db = static_cast<sqlite3*>(db_);
  std::string json = ToJson(event);
  std::vector<uint8_t> blob = Encrypt(db_key_, json);

  sqlite3_stmt* stmt = nullptr;
  const char* sql =
    "INSERT OR IGNORE INTO audit_queue(event_id, ts, kind, blob) "
    "VALUES (?, ?, ?, ?)";
  CheckSqlite(sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr), db, "prepare");
  sqlite3_bind_text(stmt, 1, event.event_id.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_int64(stmt, 2, event.timestamp_ms);
  sqlite3_bind_text(stmt, 3, event.kind.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_blob(stmt, 4, blob.data(), static_cast<int>(blob.size()),
                    SQLITE_TRANSIENT);
  int rc = sqlite3_step(stmt);
  sqlite3_finalize(stmt);
  if (rc != SQLITE_DONE) throw std::runtime_error("enqueue step");
}

std::vector<AuditEvent> AuditQueue::Drain(int batch_size) {
  sqlite3* db = static_cast<sqlite3*>(db_);
  sqlite3_stmt* stmt = nullptr;
  const char* sql =
    "SELECT event_id, blob FROM audit_queue ORDER BY ts ASC LIMIT ?";
  CheckSqlite(sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr), db, "prepare drain");
  sqlite3_bind_int(stmt, 1, batch_size);

  std::vector<AuditEvent> out;
  while (sqlite3_step(stmt) == SQLITE_ROW) {
    const uint8_t* blob = static_cast<const uint8_t*>(sqlite3_column_blob(stmt, 1));
    int blob_len = sqlite3_column_bytes(stmt, 1);
    std::string json = Decrypt(db_key_, blob, blob_len);
    out.push_back(FromJson(json));
  }
  sqlite3_finalize(stmt);
  return out;
}

int AuditQueue::Purge(const std::vector<std::string>& event_ids) {
  if (event_ids.empty()) return 0;
  sqlite3* db = static_cast<sqlite3*>(db_);
  // Build "DELETE … WHERE event_id IN (?, ?, …)" — bind one parameter
  // per id so each is escaped by the driver.
  std::string sql = "DELETE FROM audit_queue WHERE event_id IN (";
  for (size_t i = 0; i < event_ids.size(); ++i) {
    sql += (i == 0 ? "?" : ",?");
  }
  sql += ")";
  sqlite3_stmt* stmt = nullptr;
  CheckSqlite(sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr),
              db, "prepare purge");
  for (size_t i = 0; i < event_ids.size(); ++i) {
    sqlite3_bind_text(stmt, static_cast<int>(i + 1), event_ids[i].c_str(),
                      -1, SQLITE_TRANSIENT);
  }
  int rc = sqlite3_step(stmt);
  int changes = sqlite3_changes(db);
  sqlite3_finalize(stmt);
  if (rc != SQLITE_DONE) throw std::runtime_error("purge step");
  return changes;
}

int AuditQueue::Size() const {
  sqlite3* db = static_cast<sqlite3*>(db_);
  sqlite3_stmt* stmt = nullptr;
  if (sqlite3_prepare_v2(db, "SELECT COUNT(*) FROM audit_queue", -1, &stmt,
                         nullptr) != SQLITE_OK)
    return 0;
  int n = 0;
  if (sqlite3_step(stmt) == SQLITE_ROW) n = sqlite3_column_int(stmt, 0);
  sqlite3_finalize(stmt);
  return n;
}

int64_t AuditQueue::OldestTs() const {
  sqlite3* db = static_cast<sqlite3*>(db_);
  sqlite3_stmt* stmt = nullptr;
  if (sqlite3_prepare_v2(db, "SELECT MIN(ts) FROM audit_queue", -1, &stmt,
                         nullptr) != SQLITE_OK)
    return 0;
  int64_t ts = 0;
  if (sqlite3_step(stmt) == SQLITE_ROW) ts = sqlite3_column_int64(stmt, 0);
  sqlite3_finalize(stmt);
  return ts;
}

std::string NewEventId() {
  // 16 bytes -> 32 hex chars. Matches secrets.token_hex(16) in Python.
  uint8_t buf[16];
  randombytes_buf(buf, sizeof(buf));
  static const char* hex = "0123456789abcdef";
  std::string out(32, '0');
  for (int i = 0; i < 16; ++i) {
    out[2*i]   = hex[(buf[i] >> 4) & 0xF];
    out[2*i+1] = hex[ buf[i]       & 0xF];
  }
  return out;
}

double QuantizeScore(double s) {
  // Mirror src/datalake_face/audit.py:quantize_score — round-to-nearest
  // on a 0.05 grid, with a final 3-decimal-place clamp.
  double q = std::round(s / 0.05) * 0.05;
  return std::round(q * 1000.0) / 1000.0;
}

}  // namespace datalake_face::audit
