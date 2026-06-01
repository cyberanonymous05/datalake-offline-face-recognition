require "json"
package = JSON.parse(File.read(File.join(__dir__, "package.json")))

Pod::Spec.new do |s|
  s.name         = "datalake-face"
  s.version      = package["version"]
  s.summary      = package["description"]
  s.homepage     = "https://nhai.gov.in/datalake"
  s.license      = "Apache-2.0"
  s.authors      = { "NHAI" => "datalake@nhai.gov.in" }
  s.platforms    = { :ios => "12.0" }     # rule §4 hardware requirement
  s.source       = { :git => "", :tag => "#{s.version}" }
  s.requires_arc = true
  s.swift_version = "5.0"

  # Sources: the iOS module (Swift + Obj-C++) AND the *minimal* C++ core —
  # only the pieces the camera-capture demo touches. Mirrors Android's
  # `DLF_MOBILE_MINIMAL` build (cpp/CMakeLists.txt) so we don't drag in
  # libsodium / OpenSSL / SQLite, none of which the recognizer or
  # detector need. Audit queue / bundle / store stay opt-in for a
  # future "full" iOS build.
  # `cpp_local` is a physical copy of the cpp core's minimal source set
  # (types + recognizer + pipeline). CocoaPods can't reliably follow
  # `..` or symlink chains in `source_files`, so we keep these inline.
  # See cpp/CMakeLists.txt for the same set under DLF_MOBILE_MINIMAL.
  s.source_files = [
    "ios/**/*.{h,m,mm,swift}",
    "cpp_local/include/datalake_face/*.h",
    "cpp_local/src/*.cpp",
  ]
  # Only the iOS Obj-C surface is public (NativeBridge.h). The C++
  # core headers (datalake_face/*.h) include `<cstdint>` and other C++
  # standard headers that can't be parsed by the Obj-C umbrella.
  s.public_header_files = "ios/**/*.h"

  s.pod_target_xcconfig = {
    "DEFINES_MODULE" => "YES",
    "CLANG_CXX_LANGUAGE_STANDARD" => "c++17",
    "CLANG_CXX_LIBRARY" => "libc++",
    # No SWIFT_OBJC_BRIDGING_HEADER — Xcode forbids bridging headers in
    # framework targets. With DEFINES_MODULE=YES, CocoaPods generates an
    # umbrella header listing all public Obj-C headers; Swift code in
    # the same target imports the module via `import datalake_face`.
    "HEADER_SEARCH_PATHS" => [
      "\"$(PODS_TARGET_SRCROOT)/cpp_local/include\"",
      # ONNX RT C++ headers — CocoaPods exposes them under
      # `onnxruntime-c/`, but the shared C++ uses `<onnxruntime_cxx_api.h>`
      # bare, so we add the directory itself.
      "\"$(PODS_ROOT)/Headers/Public/onnxruntime-c\"",
    ].join(" "),
    "USER_HEADER_SEARCH_PATHS" =>
      "\"$(PODS_TARGET_SRCROOT)/cpp_local/include\"",
    # Recognizer on ONNX Runtime + the Core ML execution provider.
    # DLF_MOBILE_MINIMAL drops the crypto / store / audit code paths.
    "GCC_PREPROCESSOR_DEFINITIONS" =>
      "$(inherited) DLF_WITH_ONNX=1 DLF_ORT_COREML=1 DLF_MOBILE_MINIMAL=1",
  }

  s.libraries = "c++"
  s.dependency "React-Core"
  s.dependency "onnxruntime-c", "~> 1.20.0" # MIT — recognizer + Core ML EP
end
