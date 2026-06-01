package `in`.gov.nhai.datalake_face

/**
 * Bridge-side exception type raised by the JNI layer
 * (`cpp/jni/datalake_face_jni.cpp`). Carries a wire-format ReasonCode
 * string as `code` so the RN Promise rejection arrives in JS with the
 * exact same code the Python reference and the C++ core use.
 *
 * The Kotlin `wrap` helper in DatalakeFaceModule catches this and calls
 * `promise.reject(e.code, e.message)`.
 */
class NativeFaceError(val code: String, override val message: String)
    : RuntimeException(message)
