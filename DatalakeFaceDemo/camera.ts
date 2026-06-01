/**
 * Camera helper — wraps react-native-vision-camera to produce
 * `FaceFrame[]` ready for the SDK.
 *
 * This is illustrative scaffolding. The host Datalake 3.0 app already
 * owns a camera screen; the integration there feeds the same shape.
 *
 * Active-liveness prompt: the host UI shows the prompt string for
 * ~1.5 s while frames are captured. Frame N+5 is when the SDK has
 * enough data to run a decision.
 */

import { Camera } from 'react-native-vision-camera';
import type { FaceFrame } from '@nhai/datalake-face';

export interface CaptureOptions {
  target: number;
  windowMs: number;
  prompt: string;
}

export async function captureFrames(opts: CaptureOptions): Promise<FaceFrame[]> {
  const permission = await Camera.requestCameraPermission();
  if (permission !== 'granted') {
    throw new Error('camera permission denied');
  }

  // ── Real implementation outline ─────────────────────────────────────
  // 1. Mount <Camera frameProcessor={…} /> on screen.
  // 2. In the frame processor, downsample to 480x640, convert
  //    YUV_420_888 → BGR (Android) / kCVPixelFormatType_32BGRA → BGR (iOS),
  //    base64-encode, push into a JS-side ring buffer.
  // 3. Once `opts.target` frames have landed within `opts.windowMs`,
  //    resolve with the list.
  //
  // The conversion belongs in a worklet (vision-camera frame processor)
  // so it doesn't cross the bridge per-frame — only the base64 strings do.
  //
  // The host already has this glue; for the hackathon demo, the example
  // app reads pre-captured PNGs from app assets and treats them as frames
  // so the SDK pipeline can be exercised without camera permissions.
  // ────────────────────────────────────────────────────────────────────

  throw new Error(
    'captureFrames() is illustrative — wire react-native-vision-camera ' +
    'in the host app. See reactnative/README.md for the worklet shape.',
  );
}
