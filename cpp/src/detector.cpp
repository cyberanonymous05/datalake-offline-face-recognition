// FaceDetector — production: MediaPipe BlazeFace via TFLite.
//
// This file is a deliberate stub. Boundaries match
// src/datalake_face/detector.py. The TFLite wiring lives in the mobile
// port: link against tensorflowlite_c, load `face_detection_short_range.tflite`,
// and surface a `Detect(frame) -> vector<Detection>` API.
//
// Keeping this file as a TU lets CMake build the whole library and exposes
// the interface symbol so the upper layers can link.

#include "datalake_face/types.h"

namespace datalake_face {
// Placeholder symbol so the linker has something to bind from this TU.
int DetectorTUMarker() { return 0; }
}  // namespace datalake_face
