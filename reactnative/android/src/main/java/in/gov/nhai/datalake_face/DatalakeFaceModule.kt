package `in`.gov.nhai.datalake_face

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.bridge.ReadableArray
import com.facebook.react.module.annotations.ReactModule

/**
 * React Native NativeModule wrapping libdatalake_face (C++ core) via JNI.
 *
 * All public methods return a Promise — async by contract because the
 * pipeline thread inside the C++ core does real work (model inference,
 * crypto, encrypted store IO) that must not block the JS thread.
 *
 * Errors are propagated as RN PlatformExceptions with `code` set to the
 * wire ReasonCode (e.g., "PAD_FAIL"). The JS facade re-wraps these as
 * `FaceException(code, severity, message)`.
 *
 * The JSON-on-the-wire shape matches `src/datalake_face/types.py` and
 * the C++ DTOs in `cpp/include/datalake_face/types.h` so the same test
 * fixtures can drive every layer.
 */
@ReactModule(name = DatalakeFaceModule.NAME)
class DatalakeFaceModule(private val ctx: ReactApplicationContext)
    : ReactContextBaseJavaModule(ctx) {

    companion object {
        const val NAME = "DatalakeFace"
        init { System.loadLibrary("datalake_face_jni") }
    }

    private var handle: Long = 0L

    override fun getName(): String = NAME

    @ReactMethod
    fun initialize(serverPubKeyB64: String, modelDir: String?,
                   appHome: String?, logLevel: String, promise: Promise) {
        try {
            val effectiveModelDir = modelDir
                ?: (ctx.filesDir.absolutePath + "/datalake_face/models")
            val effectiveHome = appHome
                ?: (ctx.filesDir.absolutePath + "/datalake_face")
            handle = nativeInit(serverPubKeyB64, effectiveModelDir,
                                effectiveHome, logLevel)
            promise.resolve(null)
        } catch (e: NativeFaceError) {
            promise.reject(e.code, e.message)
        } catch (e: Throwable) {
            promise.reject("MODEL_LOAD_FAILED", e.message ?: "init failed")
        }
    }

    @ReactMethod fun deviceId(p: Promise) = wrap(p) { nativeDeviceId(handle) }
    @ReactMethod fun devicePubKey(p: Promise) = wrap(p) { nativeDevicePubKey(handle) }

    @ReactMethod
    fun enroll(framesJson: String, p: Promise) =
        wrap(p) { nativeEnroll(handle, framesJson) }

    @ReactMethod
    fun verify(referenceJson: String, framesJson: String,
               policy: String, p: Promise) =
        wrap(p) { nativeVerify(handle, referenceJson, framesJson, policy) }

    @ReactMethod
    fun identify(bundleB64: String, siteId: String, framesJson: String,
                 policy: String, p: Promise) =
        wrap(p) { nativeIdentify(handle, bundleB64, siteId, framesJson, policy) }

    @ReactMethod
    fun livenessOnly(framesJson: String, mode: String, p: Promise) =
        wrap(p) { nativeLivenessOnly(handle, framesJson, mode) }

    @ReactMethod
    fun ingestBundle(bundleB64: String, siteId: String, p: Promise) =
        wrap(p) { nativeIngestBundle(handle, bundleB64, siteId); "" }

    @ReactMethod
    fun purge(subjectId: String, p: Promise) =
        wrap(p) { nativePurge(handle, subjectId); "" }

    @ReactMethod
    fun getDataInventory(p: Promise) = wrap(p) { nativeDataInventory(handle) }

    @ReactMethod
    fun getSecurityJournal(consume: Boolean, p: Promise) =
        wrap(p) { nativeSecurityJournal(handle, consume) }

    @ReactMethod
    fun enqueueAuditEvent(payloadJson: String, p: Promise) =
        wrap(p) { nativeEnqueueAuditEvent(handle, payloadJson); "" }

    @ReactMethod
    fun drainAuditQueue(batchSize: Int, p: Promise) =
        wrap(p) { nativeDrainAuditQueue(handle, batchSize) }

    @ReactMethod
    fun purgeAuditEntries(idsJson: String, p: Promise) =
        wrap(p) { nativePurgeAuditEntries(handle, idsJson); "" }

    /** Embed a 112x112 aligned BGR crop (row-major, 37632 bytes) -> 512
     *  L2-normalized floats. The host's vision-camera frame processor
     *  provides the aligned crop. Backed by the ONNX recognizer
     *  (verified cosine 1.0 vs the Python reference). */
    @ReactMethod
    fun embedAligned(bgr112: ReadableArray, p: Promise) = wrap(p) {
        val bytes = ByteArray(bgr112.size())
        for (i in 0 until bgr112.size()) bytes[i] = bgr112.getInt(i).toByte()
        val emb = nativeEmbedAligned(handle, bytes)
        Arguments.createArray().apply { emb.forEach { pushDouble(it.toDouble()) } }
    }

    /** True on-device recognizer latency: median ms over `iters` native
     *  inferences (no JS-bridge overhead). */
    @ReactMethod
    fun benchmarkEmbed(iters: Int, p: Promise) =
        wrap(p) { nativeBenchmarkEmbed(handle, iters) }

    /** Enrol a person from a captured photo (file path). */
    @ReactMethod
    fun enrollFromImage(path: String, name: String, p: Promise) = wrap(p) {
        val (bgr, w, h) = decodeBGR(path)
        nativeEnrollFromImage(handle, bgr, w, h, name)
    }

    /** Identify the face in a captured photo against the enrolled gallery. */
    @ReactMethod
    fun identifyFromImage(path: String, p: Promise) = wrap(p) {
        val (bgr, w, h) = decodeBGR(path)
        nativeIdentifyFromImage(handle, bgr, w, h)   // JSON {match,name,score,second}
    }

    /** Single-frame liveness probe (head-pose / smile from YuNet landmarks). */
    @ReactMethod
    fun probe(path: String, p: Promise) = wrap(p) {
        val (bgr, w, h) = decodeBGR(path)
        nativeProbe(handle, bgr, w, h)                // JSON {face,x,y,w,h,yaw,smile,iod}
    }

    // Decode a JPEG file to BGR bytes, downscaled so the long edge <= 1280.
    private fun decodeBGR(path: String): Triple<ByteArray, Int, Int> {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        var sample = 1
        val maxEdge = maxOf(bounds.outWidth, bounds.outHeight)
        while (maxEdge / sample > 1280) sample *= 2
        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        val bmp = BitmapFactory.decodeFile(path, opts)
            ?: throw NativeFaceError("RUNTIME_DELEGATE_DRIFT", "cannot decode $path")
        val w = bmp.width; val h = bmp.height
        val px = IntArray(w * h)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        bmp.recycle()
        val bgr = ByteArray(w * h * 3)
        for (i in px.indices) {
            val c = px[i]
            bgr[i * 3] = (c and 0xFF).toByte()            // B
            bgr[i * 3 + 1] = ((c shr 8) and 0xFF).toByte()  // G
            bgr[i * 3 + 2] = ((c shr 16) and 0xFF).toByte() // R
        }
        return Triple(bgr, w, h)
    }

    private inline fun wrap(p: Promise, block: () -> Any?) {
        try {
            val v = block()
            if (v == null || v is Unit) p.resolve(null) else p.resolve(v)
        } catch (e: NativeFaceError) {
            p.reject(e.code, e.message)
        } catch (e: Throwable) {
            p.reject("MODEL_LOAD_FAILED", e.message ?: e::class.java.simpleName)
        }
    }

    // ───── JNI ─────

    private external fun nativeInit(serverPubKeyB64: String, modelDir: String,
                                    appHome: String, logLevel: String): Long
    private external fun nativeDeviceId(h: Long): String
    private external fun nativeDevicePubKey(h: Long): String
    private external fun nativeEnroll(h: Long, framesJson: String): String
    private external fun nativeVerify(h: Long, refJson: String, framesJson: String,
                                      policy: String): String
    private external fun nativeIdentify(h: Long, bundleB64: String, siteId: String,
                                        framesJson: String, policy: String): String
    private external fun nativeLivenessOnly(h: Long, framesJson: String,
                                            mode: String): String
    private external fun nativeIngestBundle(h: Long, bundleB64: String, siteId: String)
    private external fun nativePurge(h: Long, subjectId: String)
    private external fun nativeDataInventory(h: Long): String
    private external fun nativeSecurityJournal(h: Long, consume: Boolean): String
    private external fun nativeEnqueueAuditEvent(h: Long, payloadJson: String)
    private external fun nativeDrainAuditQueue(h: Long, batchSize: Int): String
    private external fun nativePurgeAuditEntries(h: Long, idsJson: String)
    private external fun nativeEmbedAligned(h: Long, bgr112: ByteArray): FloatArray
    private external fun nativeBenchmarkEmbed(h: Long, iters: Int): Double
    private external fun nativeEnrollFromImage(h: Long, bgr: ByteArray, w: Int, ht: Int, name: String): Boolean
    private external fun nativeIdentifyFromImage(h: Long, bgr: ByteArray, w: Int, ht: Int): String
    private external fun nativeProbe(h: Long, bgr: ByteArray, w: Int, ht: Int): String
}
// NativeFaceError is declared in NativeFaceError.kt (single source of truth).
