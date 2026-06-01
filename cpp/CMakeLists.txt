cmake_minimum_required(VERSION 3.20)
project(datalake_face CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# The C++ crypto deps (libsodium / OpenSSL / SQLite) aren't in the Android
# NDK, so the Android build is RECOGNIZER-ONLY (ONNX) — enough to run the
# face recognizer on-device. Desktop builds the full core (crypto + audit
# + bundle + tests); iOS gets the deps from the podspec.
if(ANDROID AND NOT DEFINED DLF_MOBILE_MINIMAL)
  set(DLF_MOBILE_MINIMAL ON)
endif()

# ──────────────────────────────────────────────────────────────────────
# Dependencies
# ──────────────────────────────────────────────────────────────────────

if(NOT DLF_MOBILE_MINIMAL)
  # libsodium for Ed25519 + X25519 sealed-box
  find_path(SODIUM_INCLUDE_DIR sodium.h
    HINTS /opt/homebrew/include /usr/local/include /usr/include)
  find_library(SODIUM_LIBRARY sodium
    HINTS /opt/homebrew/lib /usr/local/lib /usr/lib)
  if(NOT SODIUM_INCLUDE_DIR OR NOT SODIUM_LIBRARY)
    message(FATAL_ERROR "libsodium not found. brew install libsodium")
  endif()
  # OpenSSL for AES-256-GCM
  find_package(OpenSSL REQUIRED)
  # SQLite3 for the encrypted store + audit queue.
  find_package(SQLite3 REQUIRED)
endif()

# ONNX Runtime for the face recognizer.
#   Android  : onnxruntime-android AAR via Prefab (find_package below).
#   iOS      : onnxruntime-c pod headers/libs (provided by the pod build).
#   desktop  : vendored release under cpp/third_party/onnxruntime-*.
option(DLF_WITH_ONNX "Build the ONNX Runtime recognizer" OFF)
set(DLF_ORT_ANDROID_LIB "")
if(ANDROID)
  # onnxruntime-android ships no Prefab config — just headers + a per-ABI
  # libonnxruntime.so. We vendor them (extracted from the AAR) under
  # third_party/onnxruntime-android and link the .so for this ABI. The
  # Gradle onnxruntime-android dependency packages the same .so into the
  # APK for runtime.
  set(_ort_android "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-android")
  if(EXISTS "${_ort_android}/include/onnxruntime_cxx_api.h"
     AND EXISTS "${_ort_android}/lib/${ANDROID_ABI}/libonnxruntime.so")
    set(DLF_WITH_ONNX ON)
    set(ONNXRUNTIME_ROOT "${_ort_android}")
    set(DLF_ORT_ANDROID_LIB "${_ort_android}/lib/${ANDROID_ABI}/libonnxruntime.so")
    message(STATUS "ONNX Runtime: onnxruntime-android (vendored AAR, ${ANDROID_ABI})")
  endif()
else()
  if(NOT ONNXRUNTIME_ROOT)
    # Desktop release tarball naming only (NOT onnxruntime-android, which
    # is the mobile AAR with per-ABI .so under lib/<abi>/).
    file(GLOB _ort_dirs "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-osx-*"
                        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-linux-*"
                        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-win-*")
    if(_ort_dirs)
      list(GET _ort_dirs 0 ONNXRUNTIME_ROOT)
    endif()
  endif()
  if(ONNXRUNTIME_ROOT AND EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
    set(DLF_WITH_ONNX ON)
    message(STATUS "ONNX Runtime: ${ONNXRUNTIME_ROOT}")
  endif()
endif()

# tinycbor (canonical CBOR for the bundle wire format) — only needed by
# the full (non-mobile) build.
if(NOT DLF_MOBILE_MINIMAL)
  add_library(dlf_cbor STATIC src/third_party/tinycbor_minimal.cpp)
  target_include_directories(dlf_cbor PUBLIC src/third_party)
endif()

# ──────────────────────────────────────────────────────────────────────
# datalake_face core
# ──────────────────────────────────────────────────────────────────────

if(DLF_MOBILE_MINIMAL)
  # Recognizer + full pipeline (detect/align/embed/match); no crypto deps.
  set(DLF_SOURCES src/types.cpp)
  if(DLF_WITH_ONNX)
    list(APPEND DLF_SOURCES src/recognizer_onnx.cpp src/pipeline_onnx.cpp)
  endif()
else()
  set(DLF_SOURCES
    src/types.cpp
    src/bundle.cpp
    # Stubs for the parts that still need wiring — boundaries set here.
    src/detector.cpp
    src/liveness.cpp
    src/geometry.cpp
    src/store.cpp
    src/api.cpp
    src/audit_queue.cpp
  )
  if(DLF_WITH_ONNX)
    list(APPEND DLF_SOURCES src/recognizer_onnx.cpp src/pipeline_onnx.cpp)
  endif()
endif()

add_library(datalake_face STATIC ${DLF_SOURCES})
target_include_directories(datalake_face PUBLIC include PRIVATE src/third_party)
if(NOT DLF_MOBILE_MINIMAL)
  target_include_directories(datalake_face PUBLIC ${SODIUM_INCLUDE_DIR})
  target_link_libraries(datalake_face
    PUBLIC  ${SODIUM_LIBRARY} OpenSSL::Crypto SQLite::SQLite3 dlf_cbor)
endif()
if(DLF_WITH_ONNX)
  target_compile_definitions(datalake_face PUBLIC DLF_WITH_ONNX=1)
  target_include_directories(datalake_face PUBLIC "${ONNXRUNTIME_ROOT}/include")
  if(DLF_ORT_ANDROID_LIB)
    target_link_libraries(datalake_face PUBLIC "${DLF_ORT_ANDROID_LIB}")
  else()
    file(GLOB _ort_libs "${ONNXRUNTIME_ROOT}/lib/libonnxruntime*.dylib"
                        "${ONNXRUNTIME_ROOT}/lib/libonnxruntime*.so")
    target_link_libraries(datalake_face PUBLIC "${_ort_libs}")
  endif()
  # Execution-provider flags arrive as -D cache vars from the mobile
  # build; turn them into compile definitions for recognizer_onnx.cpp.
  if(DLF_ORT_NNAPI)
    target_compile_definitions(datalake_face PUBLIC DLF_ORT_NNAPI=1)
  endif()
  if(DLF_ORT_COREML)
    target_compile_definitions(datalake_face PUBLIC DLF_ORT_COREML=1)
  endif()
endif()
target_compile_options(datalake_face PRIVATE -Wall -Wextra -Wpedantic)

# ──────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────

# Tests need the full core (crypto/audit/bundle) — desktop only.
if(NOT DLF_MOBILE_MINIMAL)
  enable_testing()
  add_executable(bundle_test test/bundle_test.cpp)
  target_link_libraries(bundle_test PRIVATE datalake_face)
  add_test(NAME bundle_test COMMAND bundle_test)

  add_executable(cross_language_test test/cross_language_test.cpp)
  target_link_libraries(cross_language_test PRIVATE datalake_face)

  add_executable(audit_queue_test test/audit_queue_test.cpp)
  target_link_libraries(audit_queue_test PRIVATE datalake_face)
  add_test(NAME audit_queue_test COMMAND audit_queue_test)

  # Recognizer cross-validation against the Python reference (needs ONNX RT).
  if(DLF_WITH_ONNX)
    add_executable(recognizer_test test/recognizer_test.cpp)
    target_link_libraries(recognizer_test PRIVATE datalake_face)
    add_test(NAME recognizer_test
             COMMAND recognizer_test ${CMAKE_SOURCE_DIR}/../models/mobilefacenet.onnx)

    add_executable(pipeline_test test/pipeline_test.cpp)
    target_link_libraries(pipeline_test PRIVATE datalake_face)
    add_test(NAME pipeline_test COMMAND pipeline_test ${CMAKE_SOURCE_DIR}/../models)
  endif()
endif()

# ──────────────────────────────────────────────────────────────────────
# Android JNI shared library
# ──────────────────────────────────────────────────────────────────────
# Only built when CMake is invoked by the Android Gradle plugin (which
# sets ANDROID_PLATFORM). On a desktop build we skip the JNI .so so
# CMake doesn't need the NDK's jni.h to be present.
if(DEFINED ANDROID_PLATFORM)
  if(DLF_MOBILE_MINIMAL)
    # Recognizer-only JNI (no audit/bundle native code).
    add_library(datalake_face_jni SHARED jni/datalake_face_jni_min.cpp)
  else()
    add_library(datalake_face_jni SHARED jni/datalake_face_jni.cpp)
  endif()
  target_link_libraries(datalake_face_jni PRIVATE datalake_face)
  target_compile_options(datalake_face_jni PRIVATE
    -O3 -fvisibility=hidden -ffunction-sections -fdata-sections)
endif()
