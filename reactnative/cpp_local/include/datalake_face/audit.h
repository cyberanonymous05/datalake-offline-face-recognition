// Offline-first audit queue contract for the C++ core.
//
// Mirrors the Python reference at src/datalake_face/audit.py. The JNI
// adapter (cpp/jni/datalake_face_jni.cpp) and the Obj-C++ bridge
// (reactnative/ios/NativeBridge.mm) call into these three entry points
// from `enqueueAuditEvent`, `drainAuditQueue`, and `purgeAuditEntries`
// on the JS TurboModule.
//
// Wire format for an AuditEvent — see audit.py.
//
// All storage is encrypted with AES-256-GCM using the same db_key that
// protects the gallery bundle blobs and tamper journal. Events never
// contain a face image, an embedding, or a raw similarity score.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace datalake_face::audit {

struct AuditEvent {
    std::string event_id;      // 128-bit hex idempotency key
    std::string kind;          // "enroll" | "verify" | "identify" | "liveness" | "security"
    int64_t timestamp_ms;
    std::string context_json;  // canonical JSON object, no PII
    std::string outcome_json;  // canonical JSON object, no biometrics
};

struct SyncResult {
    int drained;
    int uploaded;
    int remaining;
};

class AuditQueue {
public:
    // Open (or create) the encrypted queue under `home`. `db_key` is the
    // 32-byte AES-256-GCM key used for all blobs.
    static AuditQueue Open(const std::string& home,
                           const std::vector<uint8_t>& db_key);

    // Producer: idempotent on `event_id` (a second enqueue is a no-op).
    void Enqueue(const AuditEvent& event);

    // Consumer: returns the oldest `batch_size` events. Does NOT remove.
    // Caller must Purge() after server-side durable commit.
    std::vector<AuditEvent> Drain(int batch_size);

    // Remove the named events. Returns count actually removed. Safe to
    // call repeatedly with the same ids.
    int Purge(const std::vector<std::string>& event_ids);

    int Size() const;
    int64_t OldestTs() const;

    ~AuditQueue();

private:
    AuditQueue() = default;
    void* db_ = nullptr;                  // sqlite3*
    std::vector<uint8_t> db_key_;
};

// New 128-bit hex idempotency key, sourced from libsodium randombytes.
std::string NewEventId();

// Quantize a similarity score onto a 0.05 grid before logging.
// Matches src/datalake_face/audit.py:quantize_score.
double QuantizeScore(double s);

}  // namespace datalake_face::audit
