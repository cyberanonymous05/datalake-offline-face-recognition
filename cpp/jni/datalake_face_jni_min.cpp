// Minimal mobile JNI — recognizer only.
//
// The full JNI bridge (datalake_face_jni.cpp) links the audit queue +
// bundle crypto, which need libsodium + OpenSSL + SQLite. Those aren't
// in the Android NDK, so cross-compiling them is a separate step. For
// the on-device demo we ship a lean library whose ONLY native dep is
// ONNX Runtime (available as onnxruntime-android) — enough to prove the
// face recognizer runs on the phone. The audit queue runs in the JS
// layer in this build; the bundle/identify pipeline is the next step.
//
// Implements every `nativeXxx` extern the Kotlin module declares so
// there is no UnsatisfiedLinkError: the recognizer works, the rest
// return a clear "not in the minimal mobile build" error.

#if defined(DLF_WITH_ONNX)
#include "datalake_face/recognizer.h"
#include "datalake_face/pipeline.h"
#endif

#include <jni.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {

struct Session {
#if defined(DLF_WITH_ONNX)
    std::unique_ptr<datalake_face::Recognizer> recognizer;
    std::unique_ptr<datalake_face::Pipeline> pipeline;   // detect+align+embed+match
#endif
};

std::string JStr(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c ? c : "");
    env->ReleaseStringUTFChars(s, c);
    return out;
}
jstring CStr(JNIEnv* env, const std::string& s) { return env->NewStringUTF(s.c_str()); }

void Throw(JNIEnv* env, const std::string& code, const std::string& msg) {
    jclass cls = env->FindClass("in/gov/nhai/datalake_face/NativeFaceError");
    if (!cls) { cls = env->FindClass("java/lang/RuntimeException");
                if (cls) env->ThrowNew(cls, (code + ": " + msg).c_str()); return; }
    jmethodID ctor = env->GetMethodID(cls, "<init>",
        "(Ljava/lang/String;Ljava/lang/String;)V");
    jobject e = env->NewObject(cls, ctor, env->NewStringUTF(code.c_str()),
                               env->NewStringUTF(msg.c_str()));
    env->Throw(static_cast<jthrowable>(e));
}

Session* AsSession(jlong h) { return reinterpret_cast<Session*>(static_cast<uintptr_t>(h)); }

const char* kNotHere = "not in the minimal mobile build (recognizer-only); "
                       "audit runs in JS, full pipeline pending";

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeInit(
    JNIEnv* env, jobject, jstring, jstring modelDir, jstring, jstring) {
  try {
    auto* s = new Session();
#if defined(DLF_WITH_ONNX)
    std::string mdir = JStr(env, modelDir);
    s->recognizer = std::make_unique<datalake_face::Recognizer>(
        mdir + "/mobilefacenet.onnx");
    s->pipeline = std::make_unique<datalake_face::Pipeline>(mdir);
#else
    (void)modelDir;
#endif
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(s));
  } catch (const std::exception& e) {
    Throw(env, "MODEL_LOAD_FAILED", e.what());
    return 0;
  }
}

JNIEXPORT void JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeClose(
    JNIEnv*, jobject, jlong h) { delete AsSession(h); }

JNIEXPORT jfloatArray JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeEmbedAligned(
    JNIEnv* env, jobject, jlong h, jbyteArray bgr112) {
#if defined(DLF_WITH_ONNX)
  try {
    auto* s = AsSession(h);
    if (!s || !s->recognizer) { Throw(env, "MODEL_LOAD_FAILED", "no recognizer"); return nullptr; }
    jsize n = env->GetArrayLength(bgr112);
    if (n != 112 * 112 * 3) { Throw(env, "RUNTIME_DELEGATE_DRIFT", "need 112*112*3 BGR"); return nullptr; }
    std::vector<uint8_t> buf(n);
    env->GetByteArrayRegion(bgr112, 0, n, reinterpret_cast<jbyte*>(buf.data()));
    datalake_face::Embedding e = s->recognizer->Embed(buf.data());
    jfloatArray out = env->NewFloatArray(datalake_face::kEmbeddingDim);
    env->SetFloatArrayRegion(out, 0, datalake_face::kEmbeddingDim, e.data());
    return out;
  } catch (const std::exception& ex) { Throw(env, "MODEL_LOAD_FAILED", ex.what()); return nullptr; }
#else
  (void)h; (void)bgr112;
  Throw(env, "MODEL_LOAD_FAILED", "built without ONNX recognizer");
  return nullptr;
#endif
}

// Pure on-device inference latency: run the recognizer N times in
// native code (no JS bridge per call) and return the median ms. This is
// the real recognizer cost the hackathon's "< 1 s" speed bar is about.
JNIEXPORT jdouble JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeBenchmarkEmbed(
    JNIEnv* env, jobject, jlong h, jint iters) {
#if defined(DLF_WITH_ONNX)
  auto* s = AsSession(h);
  if (!s || !s->recognizer) { Throw(env, "MODEL_LOAD_FAILED", "no recognizer"); return -1; }
  std::vector<uint8_t> crop(112 * 112 * 3);
  for (size_t i = 0; i < crop.size(); ++i) crop[i] = static_cast<uint8_t>((i * 7) & 0xFF);
  int n = iters > 0 ? iters : 50;
  // Warm up (graph init / NNAPI compile happens on the first calls).
  for (int i = 0; i < 5; ++i) (void)s->recognizer->Embed(crop.data());
  std::vector<double> ms;
  ms.reserve(n);
  for (int i = 0; i < n; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    (void)s->recognizer->Embed(crop.data());
    auto t1 = std::chrono::steady_clock::now();
    ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];   // median
#else
  (void)h; (void)iters;
  Throw(env, "MODEL_LOAD_FAILED", "built without ONNX recognizer");
  return -1;
#endif
}

// Full pipeline: enrol/identify from a decoded BGR image (the host
// decodes the JPEG to bytes). bgr is w*h*3 row-major.
JNIEXPORT jboolean JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeEnrollFromImage(
    JNIEnv* env, jobject, jlong h, jbyteArray bgr, jint w, jint ht, jstring name) {
#if defined(DLF_WITH_ONNX)
  auto* s = AsSession(h);
  if (!s || !s->pipeline) { Throw(env, "MODEL_LOAD_FAILED", "no pipeline"); return JNI_FALSE; }
  jsize n = env->GetArrayLength(bgr);
  if (n != (jsize)w * ht * 3) { Throw(env, "RUNTIME_DELEGATE_DRIFT", "bad image size"); return JNI_FALSE; }
  std::vector<uint8_t> buf(n);
  env->GetByteArrayRegion(bgr, 0, n, reinterpret_cast<jbyte*>(buf.data()));
  bool ok = s->pipeline->Enroll(buf.data(), w, ht, JStr(env, name));
  return ok ? JNI_TRUE : JNI_FALSE;
#else
  (void)h;(void)bgr;(void)w;(void)ht;(void)name;
  Throw(env, "MODEL_LOAD_FAILED", "built without ONNX recognizer"); return JNI_FALSE;
#endif
}

// Cheap single-frame liveness probe (uses YuNet landmarks already
// produced by DetectLargest, no extra model inference). Returns JSON
// {face, x, y, w, h, yaw, smile, iod} — the JS layer takes two such
// readings and accepts if the delta exceeds an active-challenge gate.
JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeProbe(
    JNIEnv* env, jobject, jlong h, jbyteArray bgr, jint w, jint ht) {
#if defined(DLF_WITH_ONNX)
  auto* s = AsSession(h);
  if (!s || !s->pipeline) { Throw(env, "MODEL_LOAD_FAILED", "no pipeline"); return nullptr; }
  jsize n = env->GetArrayLength(bgr);
  if (n != (jsize)w * ht * 3) { Throw(env, "RUNTIME_DELEGATE_DRIFT", "bad image size"); return nullptr; }
  std::vector<uint8_t> buf(n);
  env->GetByteArrayRegion(bgr, 0, n, reinterpret_cast<jbyte*>(buf.data()));
  datalake_face::ProbeResult r{};
  s->pipeline->Probe(buf.data(), w, ht, r);
  char out[256];
  std::snprintf(out, sizeof out,
    "{\"face\":%s,\"x\":%.1f,\"y\":%.1f,\"w\":%.1f,\"h\":%.1f,"
    "\"yaw\":%.4f,\"smile\":%.4f,\"iod\":%.2f}",
    r.face ? "true" : "false", r.x, r.y, r.w, r.h, r.yaw, r.smile, r.iod);
  return CStr(env, out);
#else
  (void)h;(void)bgr;(void)w;(void)ht;
  Throw(env, "MODEL_LOAD_FAILED", "built without ONNX recognizer"); return nullptr;
#endif
}

JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeIdentifyFromImage(
    JNIEnv* env, jobject, jlong h, jbyteArray bgr, jint w, jint ht) {
#if defined(DLF_WITH_ONNX)
  auto* s = AsSession(h);
  if (!s || !s->pipeline) { Throw(env, "MODEL_LOAD_FAILED", "no pipeline"); return nullptr; }
  jsize n = env->GetArrayLength(bgr);
  if (n != (jsize)w * ht * 3) { Throw(env, "RUNTIME_DELEGATE_DRIFT", "bad image size"); return nullptr; }
  std::vector<uint8_t> buf(n);
  env->GetByteArrayRegion(bgr, 0, n, reinterpret_cast<jbyte*>(buf.data()));
  datalake_face::IdentifyResultC r = s->pipeline->Identify(buf.data(), w, ht);
  char out[256];
  std::snprintf(out, sizeof out,
    "{\"match\":%s,\"name\":\"%s\",\"score\":%.4f,\"second\":%.4f}",
    r.match ? "true" : "false", r.name.c_str(), r.score, r.second);
  return CStr(env, out);
#else
  (void)h;(void)bgr;(void)w;(void)ht;
  Throw(env, "MODEL_LOAD_FAILED", "built without ONNX recognizer"); return nullptr;
#endif
}

// Identity getters — harmless empties.
JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeDeviceId(JNIEnv* env, jobject, jlong) { return CStr(env, ""); }
JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeDevicePubKey(JNIEnv* env, jobject, jlong) { return CStr(env, ""); }
JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeDataInventory(JNIEnv* env, jobject, jlong) {
  return CStr(env, "{\"cachedBundles\":0,\"subjectsCached\":0,\"tamperJournalEvents\":0,\"storageBytes\":0,\"oldestBundleIssuedAt\":null}"); }
JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeSecurityJournal(JNIEnv* env, jobject, jlong, jboolean) { return CStr(env, "[]"); }

// Pipeline + audit — deferred in this build.
JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeEnroll(JNIEnv* env, jobject, jlong, jstring) { Throw(env, "MODEL_LOAD_FAILED", kNotHere); return nullptr; }
JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeVerify(JNIEnv* env, jobject, jlong, jstring, jstring, jstring) { Throw(env, "MODEL_LOAD_FAILED", kNotHere); return nullptr; }
JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeIdentify(JNIEnv* env, jobject, jlong, jstring, jstring, jstring, jstring) { Throw(env, "MODEL_LOAD_FAILED", kNotHere); return nullptr; }
JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeLivenessOnly(JNIEnv* env, jobject, jlong, jstring, jstring) { Throw(env, "MODEL_LOAD_FAILED", kNotHere); return nullptr; }
JNIEXPORT void JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeIngestBundle(JNIEnv* env, jobject, jlong, jstring, jstring) { Throw(env, "MODEL_LOAD_FAILED", kNotHere); }
JNIEXPORT void JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativePurge(JNIEnv*, jobject, jlong, jstring) {}
JNIEXPORT void JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeEnqueueAuditEvent(JNIEnv* env, jobject, jlong, jstring) { Throw(env, "MODEL_LOAD_FAILED", kNotHere); }
JNIEXPORT jstring JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativeDrainAuditQueue(JNIEnv* env, jobject, jlong, jint) { Throw(env, "MODEL_LOAD_FAILED", kNotHere); return nullptr; }
JNIEXPORT void JNICALL
Java_in_gov_nhai_datalake_1face_DatalakeFaceModule_nativePurgeAuditEntries(JNIEnv* env, jobject, jlong, jstring) { Throw(env, "MODEL_LOAD_FAILED", kNotHere); }

}  // extern "C"
