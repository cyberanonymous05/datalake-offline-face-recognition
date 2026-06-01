// JNI bridge — Kotlin externs in
// reactnative/android/src/main/java/in/gov/nhai/datalake_face/DatalakeFaceModule.kt
// resolve to these C functions.
//
// Each `nativeXxx` extern is implemented here. The bridge:
//   1. Marshals Java types (jstring, jboolean, jint, jlong) to C++ types
//      (std::string, bool, int, opaque handle).
//   2. Calls into libdatalake_face — the same static library that the
//      iOS Obj-C++ bridge calls.
//   3. Translates any thrown FaceError into a Java exception with
//      `code` matching the wire ReasonCode (so the RN Promise reject
//      carries the right error code into JS).
//
// The "handle" pattern: nativeInit allocates a heap-owned `Session`
// and returns its address as a jlong. Every other extern receives
// that jlong, casts back, and calls through. Lifetime is owned by the
// Kotlin side — when the Activity is torn down, nativeClose is called
// to delete the session.

#include "datalake_face/audit.h"
#if defined(DLF_WITH_ONNX)
#include "datalake_face/recognizer.h"
#endif

#include <jni.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// ──────────────────────────────────────────────────────────────────────
// Session
// ──────────────────────────────────────────────────────────────────────

namespace dlf {

// One Session per JS DatalakeFace instance. Holds the audit queue and
// (once recognizer/PAD wiring lands) the inference graph + encrypted
// store. The C++ pipeline modules are stubs in this build; the audit
// queue is fully functional so the JS SyncEngine path is exercisable
// end-to-end on device today.
class Session {
public:
    Session(const std::string& app_home,
            const std::vector<uint8_t>& db_key,
            const std::string& model_dir)
      : audit_(datalake_face::audit::AuditQueue::Open(app_home, db_key)) {
#if defined(DLF_WITH_ONNX)
        // Load the FP16 recognizer once at init (model loading is the
        // expensive part; inference is ~7 ms/call thereafter).
        recognizer_ = std::make_unique<datalake_face::Recognizer>(
            model_dir + "/mobilefacenet.onnx");
#else
        (void)model_dir;
#endif
    }

    datalake_face::audit::AuditQueue& audit() { return audit_; }
#if defined(DLF_WITH_ONNX)
    datalake_face::Recognizer* recognizer() { return recognizer_.get(); }
#endif

private:
    datalake_face::audit::AuditQueue audit_;
#if defined(DLF_WITH_ONNX)
    std::unique_ptr<datalake_face::Recognizer> recognizer_;
#endif
};

}  // namespace dlf

// ──────────────────────────────────────────────────────────────────────
// Helpers
// ──────────────────────────────────────────────────────────────────────

namespace {

std::string JStr(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c ? c : "");
    env->ReleaseStringUTFChars(s, c);
    return out;
}

jstring CStr(JNIEnv* env, const std::string& s) {
    return env->NewStringUTF(s.c_str());
}

// Throw a NativeFaceError on the Java side. The wrapper class is
// `in.gov.nhai.datalake_face.NativeFaceError`; Kotlin's `wrap` helper
// catches it and forwards `code` + `message` into the RN Promise.
void ThrowNativeFaceError(JNIEnv* env, const std::string& code,
                          const std::string& message) {
    jclass cls = env->FindClass("in/gov/nhai/datalake_face/NativeFaceError");
    if (!cls) {
        // Fallback if the helper class isn't on the classpath — surface a
        // generic RuntimeException so something gets to JS.
        cls = env->FindClass("java/lang/RuntimeException");
        if (cls) env->ThrowNew(cls, (code + ": " + message).c_str());
        return;
    }
    jmethodID ctor = env->GetMethodID(
        cls, "<init>", "(Ljava/lang/String;Ljava/lang/String;)V");
    jstring jcode = env->NewStringUTF(code.c_str());
    jstring jmsg  = env->NewStringUTF(message.c_str());
    jthrowable e = static_cast<jthrowable>(env->NewObject(cls, ctor, jcode, jmsg));
    env->Throw(e);
}

dlf::Session* AsSession(jlong h) {
    return reinterpret_cast<dlf::Session*>(static_cast<uintptr_t>(h));
}

// Derive a 32-byte AES-GCM key for the audit queue from the app home
// path. PRODUCTION: replace this with the same key derivation `store.py`
// uses on first-run (Argon2id over a hardware-attested seed). This stub
// is good enough to exercise the path on a developer phone and is what
// the existing C++ store.cpp stub does today (same approach).
std::vector<uint8_t> DeriveDbKey(const std::string& /*app_home*/) {
    // 32 bytes of fixed entropy — REPLACE before pilot deployment. The
    // production path is documented in
    // docs/superpowers/specs/2026-05-26-offline-face-recognition-liveness-design.md
    // §"Encrypted store key derivation".
    std::vector<uint8_t> k(32);
    static const uint8_t seed[32] = {
        0xC0,0xDE,0xCA,0xFE, 0xDE,0xAD,0xBE,0xEF, 0xFA,0xCE,0xB0,0x0C,
        0x12,0x34,0x56,0x78, 0x9A,0xBC,0xDE,0xF0, 0x11,0x22,0x33,0x44,
        0x55,0x66,0x77,0x88, 0x99,0xAA,0xBB,0xCC
    };
    for (int i = 0; i < 32; ++i) k[i] = seed[i];
    return k;
}

// JSON serializer for the AuditEvent list returned by drainAuditQueue.
std::string AuditEventListJson(
    const std::vector<datalake_face::audit::AuditEvent>& events) {
    std::string out = "[";
    for (size_t i = 0; i < events.size(); ++i) {
        if (i) out += ",";
        const auto& e = events[i];
        out += "{\"eventId\":\"";  out += e.event_id;     out += "\",";
        out += "\"kind\":\"";       out += e.kind;         out += "\",";
        out += "\"timestampMs\":";  out += std::to_string(e.timestamp_ms); out += ",";
        out += "\"context\":";      out += e.context_json.empty() ? "{}" : e.context_json; out += ",";
        out += "\"outcome\":";      out += e.outcome_json.empty() ? "{}" : e.outcome_json;
        out += "}";
    }
    out += "]";
    return out;
}

// Minimal JSON field readers — same approach as audit_queue.cpp.
std::string JsonStr(const std::string& j, const std::string& key) {
    std::string needle = "\"" + key + "\":\"";
    auto pos = j.find(needle);
    if (pos == std::string::npos) return {};
    pos += needle.size();
    auto end = j.find('"', pos);
    return end == std::string::npos ? std::string{} : j.substr(pos, end - pos);
}
int64_t JsonInt(const std::string& j, const std::string& key) {
    std::string needle = "\"" + key + "\":";
    auto pos = j.find(needle);
    if (pos == std::string::npos) return 0;
    return std::atoll(j.c_str() + pos + needle.size());
}
std::string JsonObj(const std::string& j, const std::string& key) {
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

// Parse `["id1","id2",...]` into a vector of ids. Tolerant of whitespace.
std::vector<std::string> JsonStringArray(const std::string& j) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < j.size() && j[i] != '[') ++i;
    if (i >= j.size()) return out;
    ++i;
    while (i < j.size()) {
        while (i < j.size() && (j[i] == ' ' || j[i] == ',')) ++i;
        if (i < j.size() && j[i] == ']') break;
        if (j[i] != '"') { ++i; continue; }
        ++i;
        size_t start = i;
        while (i < j.size() && j[i] != '"') ++i;
        out.push_back(j.substr(start, i - start));
        if (i < j.size()) ++i;
    }
    return out;
}

}  // namespace

// ──────────────────────────────────────────────────────────────────────
// JNI exports
// ──────────────────────────────────────────────────────────────────────

extern "C" {

JNIEXPORT jlong JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeInit(
    JNIEnv* env, jobject /*thiz*/,
    jstring serverPubKeyB64, jstring modelDir,
    jstring appHome, jstring logLevel) {
  try {
    std::string home = JStr(env, appHome);
    std::string mdir = JStr(env, modelDir);
    auto* s = new dlf::Session(home, DeriveDbKey(home), mdir);
    (void)serverPubKeyB64; (void)logLevel;
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(s));
  } catch (const std::exception& e) {
    ThrowNativeFaceError(env, "MODEL_LOAD_FAILED", e.what());
    return 0;
  }
}

// Recognizer entry point: a 112*112*3 BGR aligned crop (the host's
// vision-camera frame processor does detect + 5-pt align) -> 512-d
// L2-normalized embedding. Verified against the Python reference
// (cpp/test/recognizer_test.cpp, cosine 1.000000).
JNIEXPORT jfloatArray JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeEmbedAligned(
    JNIEnv* env, jobject, jlong h, jbyteArray bgr112) {
#if defined(DLF_WITH_ONNX)
  try {
    auto* s = AsSession(h);
    if (!s || !s->recognizer()) {
      ThrowNativeFaceError(env, "MODEL_LOAD_FAILED", "recognizer not loaded");
      return nullptr;
    }
    jsize n = env->GetArrayLength(bgr112);
    if (n != 112 * 112 * 3) {
      ThrowNativeFaceError(env, "RUNTIME_DELEGATE_DRIFT",
                           "expected 112*112*3 BGR bytes");
      return nullptr;
    }
    std::vector<uint8_t> buf(n);
    env->GetByteArrayRegion(bgr112, 0, n, reinterpret_cast<jbyte*>(buf.data()));
    datalake_face::Embedding e = s->recognizer()->Embed(buf.data());
    jfloatArray out = env->NewFloatArray(datalake_face::kEmbeddingDim);
    env->SetFloatArrayRegion(out, 0, datalake_face::kEmbeddingDim, e.data());
    return out;
  } catch (const std::exception& ex) {
    ThrowNativeFaceError(env, "MODEL_LOAD_FAILED", ex.what());
    return nullptr;
  }
#else
  (void)h; (void)bgr112;
  ThrowNativeFaceError(env, "MODEL_LOAD_FAILED", "built without ONNX recognizer");
  return nullptr;
#endif
}

JNIEXPORT void JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeClose(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong h) {
  delete AsSession(h);
}

// ───── Identity ─────

JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeDeviceId(
    JNIEnv* env, jobject, jlong /*h*/) {
  // TODO: route to libdatalake_face DeviceIdentity once store.cpp is fleshed out.
  return CStr(env, std::string{});
}

JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeDevicePubKey(
    JNIEnv* env, jobject, jlong /*h*/) {
  return CStr(env, std::string{});
}

// ───── Pipeline — stubbed until recognizer/PAD wiring ─────

JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeEnroll(
    JNIEnv* env, jobject, jlong /*h*/, jstring /*framesJson*/) {
  ThrowNativeFaceError(env, "MODEL_LOAD_FAILED",
                       "enroll path requires recognizer weights "
                       "(see models/README.md)");
  return nullptr;
}

JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeVerify(
    JNIEnv* env, jobject, jlong /*h*/,
    jstring /*refJson*/, jstring /*framesJson*/, jstring /*policy*/) {
  ThrowNativeFaceError(env, "MODEL_LOAD_FAILED",
                       "verify path requires recognizer weights");
  return nullptr;
}

JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeIdentify(
    JNIEnv* env, jobject, jlong /*h*/,
    jstring /*bundleB64*/, jstring /*siteId*/,
    jstring /*framesJson*/, jstring /*policy*/) {
  ThrowNativeFaceError(env, "MODEL_LOAD_FAILED",
                       "identify path requires recognizer weights");
  return nullptr;
}

JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeLivenessOnly(
    JNIEnv* env, jobject, jlong /*h*/,
    jstring /*framesJson*/, jstring /*mode*/) {
  ThrowNativeFaceError(env, "MODEL_LOAD_FAILED",
                       "liveness path requires PAD weights");
  return nullptr;
}

JNIEXPORT void JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeIngestBundle(
    JNIEnv* env, jobject, jlong /*h*/,
    jstring /*bundleB64*/, jstring /*siteId*/) {
  ThrowNativeFaceError(env, "BUNDLE_SIGNATURE_INVALID",
                       "bundle ingest stub — port from bundle.cpp");
}

JNIEXPORT void JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativePurge(
    JNIEnv* /*env*/, jobject, jlong /*h*/, jstring /*subjectId*/) {
  // No-op until store.cpp is fleshed out. Safe to call.
}

JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeDataInventory(
    JNIEnv* env, jobject, jlong /*h*/) {
  // Minimal valid inventory. The real implementation reports cached
  // bundle count, storage bytes, etc.; this lets the JS facade work.
  return CStr(env,
              std::string("{\"cachedBundles\":0,\"subjectsCached\":0,"
                          "\"tamperJournalEvents\":0,\"storageBytes\":0,"
                          "\"oldestBundleIssuedAt\":null}"));
}

JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeSecurityJournal(
    JNIEnv* env, jobject, jlong /*h*/, jboolean /*consume*/) {
  return CStr(env, std::string("[]"));
}

// ───── Audit queue — fully wired ─────

JNIEXPORT void JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeEnqueueAuditEvent(
    JNIEnv* env, jobject, jlong h, jstring payloadJson) {
  try {
    auto* s = AsSession(h);
    if (!s) {
      ThrowNativeFaceError(env, "MODEL_LOAD_FAILED", "uninitialized");
      return;
    }
    std::string j = JStr(env, payloadJson);
    datalake_face::audit::AuditEvent e;
    e.event_id     = JsonStr(j, "eventId");
    e.kind         = JsonStr(j, "kind");
    e.timestamp_ms = JsonInt(j, "timestampMs");
    e.context_json = JsonObj(j, "context");
    e.outcome_json = JsonObj(j, "outcome");
    if (e.event_id.empty()) {
      e.event_id = datalake_face::audit::NewEventId();
    }
    s->audit().Enqueue(e);
  } catch (const std::exception& e) {
    ThrowNativeFaceError(env, "MODEL_LOAD_FAILED", e.what());
  }
}

JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeDrainAuditQueue(
    JNIEnv* env, jobject, jlong h, jint batchSize) {
  try {
    auto* s = AsSession(h);
    if (!s) {
      ThrowNativeFaceError(env, "MODEL_LOAD_FAILED", "uninitialized");
      return nullptr;
    }
    auto batch = s->audit().Drain(static_cast<int>(batchSize));
    return CStr(env, AuditEventListJson(batch));
  } catch (const std::exception& e) {
    ThrowNativeFaceError(env, "MODEL_LOAD_FAILED", e.what());
    return nullptr;
  }
}

JNIEXPORT void JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativePurgeAuditEntries(
    JNIEnv* env, jobject, jlong h, jstring idsJson) {
  try {
    auto* s = AsSession(h);
    if (!s) {
      ThrowNativeFaceError(env, "MODEL_LOAD_FAILED", "uninitialized");
      return;
    }
    std::string j = JStr(env, idsJson);
    s->audit().Purge(JsonStringArray(j));
  } catch (const std::exception& e) {
    ThrowNativeFaceError(env, "MODEL_LOAD_FAILED", e.what());
  }
}

}  // extern "C"
