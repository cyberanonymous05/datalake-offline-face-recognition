// Obj-C++ adapter to libdatalake_face. Compiled as .mm so it can
// include C++ headers; exposes a pure Obj-C API to Swift.
//
// Mirrors cpp/jni/datalake_face_jni.cpp method-for-method.
//
// iOS 12.0 compatible — no async/await, no @MainActor, no SwiftUI,
// no Combine. Pure Foundation + libdatalake_face.

#import "NativeBridge.h"
#import <UIKit/UIKit.h>
#import <CoreGraphics/CoreGraphics.h>

#if !defined(DLF_MOBILE_MINIMAL)
#include "datalake_face/audit.h"
#endif
#if defined(DLF_WITH_ONNX)
#include "datalake_face/recognizer.h"
#include "datalake_face/pipeline.h"
#endif

#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

// ──────────────────────────────────────────────────────────────────────
// Session — same shape as the JNI side.
// ──────────────────────────────────────────────────────────────────────

namespace {

class Session {
public:
    Session(const std::string& /*app_home*/,
            const std::vector<uint8_t>& /*db_key*/,
            const std::string& model_dir) {
#if !defined(DLF_MOBILE_MINIMAL)
        audit_ = std::make_unique<datalake_face::audit::AuditQueue>(
            datalake_face::audit::AuditQueue::Open(/*app_home*/{}, /*db_key*/{}));
#endif
#if defined(DLF_WITH_ONNX)
        recognizer_ = std::make_unique<datalake_face::Recognizer>(
            model_dir + "/mobilefacenet.onnx");
        pipeline_   = std::make_unique<datalake_face::Pipeline>(model_dir);
#else
        (void)model_dir;
#endif
    }
#if !defined(DLF_MOBILE_MINIMAL)
    datalake_face::audit::AuditQueue* audit() { return audit_.get(); }
#endif
#if defined(DLF_WITH_ONNX)
    datalake_face::Recognizer* recognizer() { return recognizer_.get(); }
    datalake_face::Pipeline*   pipeline()   { return pipeline_.get(); }
#endif
private:
#if !defined(DLF_MOBILE_MINIMAL)
    std::unique_ptr<datalake_face::audit::AuditQueue> audit_;
#endif
#if defined(DLF_WITH_ONNX)
    std::unique_ptr<datalake_face::Recognizer> recognizer_;
    std::unique_ptr<datalake_face::Pipeline>   pipeline_;
#endif
};

#if defined(DLF_WITH_ONNX)
// Decode a JPEG/PNG/HEIC file to a row-major BGR uint8 buffer using
// UIKit + CoreGraphics. Downscales so the long edge <= 1280 (matches
// the Android BitmapFactory inSampleSize path).
static bool DecodeBGR(NSString* path, std::vector<uint8_t>& out,
                      int& wOut, int& hOut) {
    UIImage* ui = [UIImage imageWithContentsOfFile:path];
    if (!ui || !ui.CGImage) return false;
    CGImageRef src = ui.CGImage;
    size_t W = CGImageGetWidth(src), H = CGImageGetHeight(src);
    if (W == 0 || H == 0) return false;
    double scale = 1.0;
    size_t mx = std::max(W, H);
    while (mx / scale > 1280.0) scale *= 2.0;
    size_t dw = (size_t)(W / scale), dh = (size_t)(H / scale);
    if (!dw || !dh) return false;

    std::vector<uint8_t> bgra(dw * dh * 4);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    // kCGImageAlphaPremultipliedFirst + kCGBitmapByteOrder32Little =
    // memory layout BGRA per pixel (byte order: B,G,R,A).
    CGContextRef ctx = CGBitmapContextCreate(
        bgra.data(), dw, dh, 8, dw * 4, cs,
        kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
    CGColorSpaceRelease(cs);
    if (!ctx) return false;
    CGContextDrawImage(ctx, CGRectMake(0, 0, dw, dh), src);
    CGContextRelease(ctx);

    out.assign(dw * dh * 3, 0);
    for (size_t i = 0, j = 0; i < bgra.size(); i += 4, j += 3) {
        out[j]     = bgra[i];      // B
        out[j + 1] = bgra[i + 1];  // G
        out[j + 2] = bgra[i + 2];  // R
    }
    wOut = (int)dw; hOut = (int)dh;
    return true;
}
#endif

std::string Std(NSString* s) {
    return s ? std::string(s.UTF8String) : std::string{};
}

NSString* NS(const std::string& s) {
    return [NSString stringWithUTF8String:s.c_str()];
}

NSError* MakeError(const std::string& code, const std::string& message) {
    return [NSError errorWithDomain:@"DatalakeFace"
                               code:0
                           userInfo:@{
        @"code":    NS(code),
        NSLocalizedDescriptionKey: NS(message),
    }];
}

std::vector<uint8_t> DeriveDbKey(const std::string& /*app_home*/) {
    // Matches the JNI bridge — same stub seed, same procurement note.
    // PRODUCTION: replace with hardware-attested key derivation
    // (Keychain on iOS, equivalent of Android Keystore on Android).
    static const uint8_t seed[32] = {
        0xC0,0xDE,0xCA,0xFE, 0xDE,0xAD,0xBE,0xEF, 0xFA,0xCE,0xB0,0x0C,
        0x12,0x34,0x56,0x78, 0x9A,0xBC,0xDE,0xF0, 0x11,0x22,0x33,0x44,
        0x55,0x66,0x77,0x88, 0x99,0xAA,0xBB,0xCC
    };
    return std::vector<uint8_t>(seed, seed + 32);
}

#if !defined(DLF_MOBILE_MINIMAL)
std::string AuditEventListJson(
    const std::vector<datalake_face::audit::AuditEvent>& events) {
    std::string out = "[";
    for (size_t i = 0; i < events.size(); ++i) {
        if (i) out += ",";
        const auto& e = events[i];
        out += "{\"eventId\":\""; out += e.event_id; out += "\",";
        out += "\"kind\":\"";      out += e.kind;     out += "\",";
        out += "\"timestampMs\":"; out += std::to_string(e.timestamp_ms); out += ",";
        out += "\"context\":";     out += e.context_json.empty() ? "{}" : e.context_json; out += ",";
        out += "\"outcome\":";     out += e.outcome_json.empty() ? "{}" : e.outcome_json;
        out += "}";
    }
    out += "]";
    return out;
}
#endif

// Minimal JSON readers — same trio as the JNI bridge.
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
// NativeBridge
// ──────────────────────────────────────────────────────────────────────

@implementation NativeBridge {
    std::unique_ptr<Session> _session;
}

- (instancetype)init {
    if ((self = [super init])) {
        _session = nullptr;
    }
    return self;
}

- (BOOL)initializeWithServerPubKeyB64:(NSString *)serverPubKeyB64
                             modelDir:(NSString *)modelDir
                              appHome:(NSString *)appHome
                             logLevel:(NSString *)logLevel
                                error:(NSError **)error {
    (void)serverPubKeyB64; (void)logLevel;
    try {
        std::string home = Std(appHome);
        _session = std::make_unique<Session>(home, DeriveDbKey(home), Std(modelDir));
        return YES;
    } catch (const std::exception& e) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", e.what());
        return NO;
    }
}

- (nullable NSString *)deviceIdWithError:(NSError **)error {
    (void)error;
    return @"";
}

- (nullable NSString *)devicePubKeyWithError:(NSError **)error {
    (void)error;
    return @"";
}

- (nullable NSString *)enrollFramesJson:(NSString *)framesJson
                                  error:(NSError **)error {
    (void)framesJson;
    if (error) *error = MakeError(
        "MODEL_LOAD_FAILED",
        "enroll path requires recognizer weights (see models/README.md)");
    return nil;
}

- (nullable NSString *)verifyReferenceJson:(NSString *)referenceJson
                                framesJson:(NSString *)framesJson
                                    policy:(NSString *)policy
                                     error:(NSError **)error {
    (void)referenceJson; (void)framesJson; (void)policy;
    if (error) *error = MakeError("MODEL_LOAD_FAILED",
                                  "verify path requires recognizer weights");
    return nil;
}

- (nullable NSString *)identifyBundleB64:(NSString *)bundleB64
                                  siteId:(NSString *)siteId
                              framesJson:(NSString *)framesJson
                                  policy:(NSString *)policy
                                   error:(NSError **)error {
    (void)bundleB64; (void)siteId; (void)framesJson; (void)policy;
    if (error) *error = MakeError("MODEL_LOAD_FAILED",
                                  "identify path requires recognizer weights");
    return nil;
}

- (nullable NSString *)livenessOnlyFramesJson:(NSString *)framesJson
                                         mode:(NSString *)mode
                                        error:(NSError **)error {
    (void)framesJson; (void)mode;
    if (error) *error = MakeError("MODEL_LOAD_FAILED",
                                  "liveness path requires PAD weights");
    return nil;
}

- (BOOL)ingestBundleBundleB64:(NSString *)bundleB64
                       siteId:(NSString *)siteId
                        error:(NSError **)error {
    (void)bundleB64; (void)siteId;
    if (error) *error = MakeError("BUNDLE_SIGNATURE_INVALID",
                                  "bundle ingest stub — port from bundle.cpp");
    return NO;
}

- (BOOL)purgeSubjectId:(NSString *)subjectId
                 error:(NSError **)error {
    (void)subjectId; (void)error;
    return YES;  // safe no-op until store.cpp is fleshed out
}

- (nullable NSString *)dataInventoryWithError:(NSError **)error {
    (void)error;
    return @"{\"cachedBundles\":0,\"subjectsCached\":0,"
            "\"tamperJournalEvents\":0,\"storageBytes\":0,"
            "\"oldestBundleIssuedAt\":null}";
}

- (nullable NSString *)securityJournalConsume:(BOOL)consume
                                        error:(NSError **)error {
    (void)consume; (void)error;
    return @"[]";
}

// ───── Audit queue — only compiled in the full (non-minimal) build,
// which links libsodium. The minimal iOS build (camera demo) returns
// a not-supported error from these endpoints; they're not on the
// active call path.

- (BOOL)enqueueAuditEventPayloadJson:(NSString *)payloadJson
                               error:(NSError **)error {
#if !defined(DLF_MOBILE_MINIMAL)
    if (!_session) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", "uninitialized");
        return NO;
    }
    try {
        std::string j = Std(payloadJson);
        datalake_face::audit::AuditEvent e;
        e.event_id     = JsonStr(j, "eventId");
        e.kind         = JsonStr(j, "kind");
        e.timestamp_ms = JsonInt(j, "timestampMs");
        e.context_json = JsonObj(j, "context");
        e.outcome_json = JsonObj(j, "outcome");
        if (e.event_id.empty()) {
            e.event_id = datalake_face::audit::NewEventId();
        }
        _session->audit()->Enqueue(e);
        return YES;
    } catch (const std::exception& ex) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", ex.what());
        return NO;
    }
#else
    (void)payloadJson;
    if (error) *error = MakeError("MODEL_LOAD_FAILED",
        "audit queue not in the minimal mobile build");
    return NO;
#endif
}

- (nullable NSString *)drainAuditQueueBatchSize:(NSInteger)batchSize
                                          error:(NSError **)error {
#if !defined(DLF_MOBILE_MINIMAL)
    if (!_session) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", "uninitialized");
        return nil;
    }
    try {
        auto batch = _session->audit()->Drain(static_cast<int>(batchSize));
        return NS(AuditEventListJson(batch));
    } catch (const std::exception& ex) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", ex.what());
        return nil;
    }
#else
    (void)batchSize;
    if (error) *error = MakeError("MODEL_LOAD_FAILED",
        "audit queue not in the minimal mobile build");
    return nil;
#endif
}

- (BOOL)purgeAuditEntriesIdsJson:(NSString *)idsJson
                           error:(NSError **)error {
#if !defined(DLF_MOBILE_MINIMAL)
    if (!_session) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", "uninitialized");
        return NO;
    }
    try {
        _session->audit()->Purge(JsonStringArray(Std(idsJson)));
        return YES;
    } catch (const std::exception& ex) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", ex.what());
        return NO;
    }
#else
    (void)idsJson;
    if (error) *error = MakeError("MODEL_LOAD_FAILED",
        "audit queue not in the minimal mobile build");
    return NO;
#endif
}

- (nullable NSArray<NSNumber *> *)embedAligned:(NSData *)bgr112
                                         error:(NSError **)error {
#if defined(DLF_WITH_ONNX)
    if (!_session || !_session->recognizer()) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", "recognizer not loaded");
        return nil;
    }
    if (bgr112.length != 112 * 112 * 3) {
        if (error) *error = MakeError("RUNTIME_DELEGATE_DRIFT",
                                      "expected 112*112*3 BGR bytes");
        return nil;
    }
    try {
        datalake_face::Embedding e =
            _session->recognizer()->Embed((const uint8_t*)bgr112.bytes);
        NSMutableArray<NSNumber *> *out =
            [NSMutableArray arrayWithCapacity:datalake_face::kEmbeddingDim];
        for (int i = 0; i < datalake_face::kEmbeddingDim; ++i)
            [out addObject:@(e[i])];
        return out;
    } catch (const std::exception& ex) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", ex.what());
        return nil;
    }
#else
    (void)bgr112;
    if (error) *error = MakeError("MODEL_LOAD_FAILED", "built without ONNX recognizer");
    return nil;
#endif
}

- (double)benchmarkEmbed:(NSInteger)iters
                   error:(NSError **)error {
#if defined(DLF_WITH_ONNX)
    if (!_session || !_session->recognizer()) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", "recognizer not loaded");
        return -1;
    }
    try {
        std::vector<uint8_t> dummy(112 * 112 * 3, 128);
        // Warm-up once (first call pays kernel allocation cost).
        (void)_session->recognizer()->Embed(dummy.data());
        std::vector<double> ms;
        ms.reserve((size_t)iters);
        for (NSInteger i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            (void)_session->recognizer()->Embed(dummy.data());
            auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    } catch (const std::exception& ex) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", ex.what());
        return -1;
    }
#else
    (void)iters;
    if (error) *error = MakeError("MODEL_LOAD_FAILED", "built without ONNX recognizer");
    return -1;
#endif
}

- (BOOL)enrollFromImagePath:(NSString *)path
                       name:(NSString *)name {
#if defined(DLF_WITH_ONNX)
    if (!_session || !_session->pipeline()) { NSLog(@"[dlf] enroll: pipeline not loaded"); return NO; }
    std::vector<uint8_t> bgr; int w = 0, h = 0;
    if (!DecodeBGR(path, bgr, w, h)) { NSLog(@"[dlf] enroll: decode failed for %@", path); return NO; }
    try {
        return _session->pipeline()->Enroll(bgr.data(), w, h, Std(name)) ? YES : NO;
    } catch (const std::exception& ex) {
        NSLog(@"[dlf] enroll exception: %s", ex.what());
        return NO;
    }
#else
    (void)path; (void)name;
    NSLog(@"[dlf] enroll: built without ONNX recognizer");
    return NO;
#endif
}

- (nullable NSString *)probePath:(NSString *)path
                           error:(NSError **)error {
#if defined(DLF_WITH_ONNX)
    if (!_session || !_session->pipeline()) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", "pipeline not loaded");
        return nil;
    }
    std::vector<uint8_t> bgr; int w = 0, h = 0;
    if (!DecodeBGR(path, bgr, w, h)) {
        if (error) *error = MakeError("RUNTIME_DELEGATE_DRIFT", "cannot decode image");
        return nil;
    }
    try {
        datalake_face::ProbeResult r{};
        _session->pipeline()->Probe(bgr.data(), w, h, r);
        char out[256];
        std::snprintf(out, sizeof out,
          "{\"face\":%s,\"x\":%.1f,\"y\":%.1f,\"w\":%.1f,\"h\":%.1f,"
          "\"yaw\":%.4f,\"smile\":%.4f,\"iod\":%.2f}",
          r.face ? "true" : "false", r.x, r.y, r.w, r.h, r.yaw, r.smile, r.iod);
        return NS(std::string(out));
    } catch (const std::exception& ex) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", ex.what());
        return nil;
    }
#else
    (void)path;
    if (error) *error = MakeError("MODEL_LOAD_FAILED", "built without ONNX recognizer");
    return nil;
#endif
}

- (nullable NSString *)identifyFromImagePath:(NSString *)path
                                       error:(NSError **)error {
#if defined(DLF_WITH_ONNX)
    if (!_session || !_session->pipeline()) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", "pipeline not loaded");
        return nil;
    }
    std::vector<uint8_t> bgr; int w = 0, h = 0;
    if (!DecodeBGR(path, bgr, w, h)) {
        if (error) *error = MakeError("RUNTIME_DELEGATE_DRIFT",
                                      "cannot decode image");
        return nil;
    }
    try {
        datalake_face::IdentifyResultC r =
            _session->pipeline()->Identify(bgr.data(), w, h);
        char out[256];
        std::snprintf(out, sizeof out,
            "{\"match\":%s,\"name\":\"%s\",\"score\":%.4f,\"second\":%.4f}",
            r.match ? "true" : "false", r.name.c_str(), r.score, r.second);
        return NS(std::string(out));
    } catch (const std::exception& ex) {
        if (error) *error = MakeError("MODEL_LOAD_FAILED", ex.what());
        return nil;
    }
#else
    (void)path;
    if (error) *error = MakeError("MODEL_LOAD_FAILED", "built without ONNX recognizer");
    return nil;
#endif
}

@end
