#!/usr/bin/env bash
#
# Scaffold a runnable React Native host app that consumes the local
# @nhai/datalake-face library, on a machine that has the RN toolchain.
#
# The example/ folder ships only the screens (App.tsx, LatencyHarness.tsx,
# …); a real RN app also needs the native project shells (android/, ios/),
# Metro/Babel config, and an entry point. Rather than hand-vendor a huge
# Xcode/Gradle tree, we generate a fresh app with the official RN CLI and
# drop our screens + local library into it. This is the standard way to
# run an RN native library.
#
# Run from the repo root:  bash reactnative/example/setup_app.sh
#
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
APP_DIR="$REPO/DatalakeFaceDemo"
RN_VERSION="0.73.0"           # matches reactnative/package.json devDep

echo "==> repo:        $REPO"
echo "==> scaffolding: $APP_DIR  (RN $RN_VERSION)"

command -v node >/dev/null || { echo "node not found"; exit 1; }

if [ -d "$APP_DIR" ]; then
  echo "    $APP_DIR exists — skipping init (delete it to re-scaffold)"
else
  npx @react-native-community/cli@latest init DatalakeFaceDemo \
      --version "$RN_VERSION" --directory "$APP_DIR" --skip-install
fi

cd "$APP_DIR"

echo "==> installing deps + local library"
# Local file dependency on the library package; autolinking picks up the
# native module (Kotlin/JNI + Swift/Obj-C++) from reactnative/.
npm install
npm install "file:$REPO/reactnative"
npm install react-native-vision-camera

echo "==> wiring example screens"
cp "$REPO/reactnative/example/App.tsx"            App.tsx
cp "$REPO/reactnative/example/LatencyHarness.tsx" LatencyHarness.tsx
cp "$REPO/reactnative/example/config.ts"          config.ts        2>/dev/null || true
cp "$REPO/reactnative/example/galleryBundle.ts"   galleryBundle.ts 2>/dev/null || true
cp "$REPO/reactnative/example/camera.ts"          camera.ts        2>/dev/null || true

echo "==> Android: pointing CMake at the shared C++ core"
echo "    (the library's android/build.gradle already references ../../cpp)"

if command -v pod >/dev/null 2>&1 && [ -d "/Applications/Xcode.app" ]; then
  echo "==> iOS: pod install"
  ( cd ios && pod install ) || echo "    pod install failed — fine for Android-first; re-run after Xcode is set up"
else
  echo "    Skipping pod install (full Xcode not detected). Run 'cd ios && pod install' after installing Xcode."
fi

cat <<EOF

==> done. To run:

  cd "$APP_DIR"
  npm start              # terminal 1: Metro bundler

  # terminal 2:
  npm run android        # needs Android SDK 34 + NDK + an emulator/device
  npm run ios            # needs full Xcode + a simulator

See TESTING.md (repo root) for prerequisites and what each screen exercises.
EOF
