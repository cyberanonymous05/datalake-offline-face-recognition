# Run the demo on iPhone — step-by-step

The Android demo is already proven on the Vivo V2041 (init OK,
31 ms/face latency, MATCH score 0.926). The same C++ pipeline + JS
UI runs on iOS via the mirrored bridge code in `reactnative/ios/`.
What's left is purely the Apple toolchain setup.

---

## Step 1 — install Xcode  (~45 min, one-time)

Mac App Store → search **Xcode** → **Get**.

When it finishes:

```bash
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
open /Applications/Xcode.app    # accept the license + let it install platform components
```

You also need an Apple ID added to Xcode (free tier is fine for
personal-device signing):

> Xcode → Settings → Accounts → **+** → Apple ID → sign in

---

## Step 2 — unlock the iPhone and trust this Mac

1. Plug iPhone into the Mac with a data-capable Lightning/USB-C cable.
2. Unlock the phone.
3. A **"Trust This Computer?"** dialog appears — tap **Trust** and enter the passcode.
4. Verify visibility:

```bash
xcrun xctrace list devices
```

You should see your iPhone listed.

Also turn on Developer Mode on the iPhone (iOS 16+):
> Settings → Privacy & Security → **Developer Mode** → on → reboot

---

## Step 3 — install the iOS dependencies (one command)

```bash
cd "/Users/adeshkanna/Desktop/nhai /DatalakeFaceDemo/ios"
pod install --repo-update
```

This auto-links `@nhai/datalake-face` (your native module — already
includes the new `enrollFromImage` / `identifyFromImage` / `benchmarkEmbed`
methods) and `react-native-image-picker` (camera capture).

If this fails on `glog.podspec` it means Xcode is not yet selected
as the active developer dir — go back to Step 1's `xcode-select -s`.

---

## Step 4 — open in Xcode and add the model files

```bash
open DatalakeFaceDemo.xcworkspace
```

(Use the **`.xcworkspace`**, NOT the `.xcodeproj` — CocoaPods requires
the workspace.)

In Xcode's left-side Project Navigator:

1. Right-click the **DatalakeFaceDemo** group (yellow folder, top of
   tree) → **Add Files to "DatalakeFaceDemo"…**
2. Navigate to `DatalakeFaceDemo/ios/DatalakeFaceDemo/Models/` (the
   models are already staged there: `mobilefacenet.onnx` 6.5 MB and
   `face_detection_yunet_2023mar.onnx` 227 KB).
3. Select **both** `.onnx` files.
4. In the dialog:
   - ✅ **Copy items if needed**
   - ✅ **Create folder references** (blue folder icon, not yellow group)
   - ✅ **Add to target: DatalakeFaceDemo**
   - Click **Add**.

Verify: select the DatalakeFaceDemo target → **Build Phases** →
**Copy Bundle Resources** — both `.onnx` files should be listed.

---

## Step 5 — set the signing team

In Xcode → click the **DatalakeFaceDemo** project (top of tree) →
**DatalakeFaceDemo** target → **Signing & Capabilities**:

- **Team**: pick your Apple ID
- **Bundle Identifier**: leave as-is (`org.reactjs.native.example.DatalakeFaceDemo`),
  or change to something unique like `com.adesh.datalakefacedemo` if
  Xcode says "bundle identifier is not available".

---

## Step 6 — pick your iPhone as the run target and Build & Run

Top of Xcode window → device dropdown → select your iPhone (not
"Any iOS Device" or a simulator).

Press **▶ Run** (or `Cmd-R`).

First build takes 3–5 min (C++ core + ONNX RT compile). Subsequent
builds are seconds.

If the app installs but won't launch with "untrusted developer":

> On the iPhone: Settings → General → **VPN & Device Management** →
> tap your Apple ID under "Developer App" → **Trust**.

Then tap the **DatalakeFaceDemo** icon on the phone.

---

## Step 7 — run the same demo flow you ran on Android

1. **1. Initialize** → log: `✅ initialized (detector + recognizer loaded)`
2. **Latency** → on iOS the CoreML execution provider should hit
   ≈ 5–15 ms (vs Android's 31 ms on CPU); worst case CPU is still
   ≈ 30 ms, well under the 1 s rule.
3. Type your name → **2. Enrol (photo)** → take 3 photos.
4. **3. Identify (photo)** → take a fresh photo → `✅ MATCH: <name>  (score …)`.

---

## If anything breaks

- **"file not found: onnxruntime_cxx_api.h"** during build → the
  `onnxruntime-c` CocoaPod for your version doesn't expose C++ wrapper
  headers. Edit `reactnative/datalake-face.podspec` and switch the
  dependency to `onnxruntime-objc` (or the prebuilt iOS framework from
  Microsoft's release page). Then re-run `pod install`.
- **"models not found" at runtime** → the `.onnx` files weren't added
  to "Copy Bundle Resources". Re-do Step 4, paying attention to the
  "Add to target" checkbox.
- **Camera permission popup never appears** → confirm
  `NSCameraUsageDescription` is in `Info.plist` (it is, already added).
- **Anything else** → grab the Xcode build log or the device console
  (Window → Devices and Simulators → select iPhone → "Open Console")
  and share it.
