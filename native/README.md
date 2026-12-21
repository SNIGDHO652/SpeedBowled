# SpeedBowled for Android and Windows

[Downloads](https://speedbowled-downloads.onrender.com) · [Build history](https://github.com/SNIGDHO652/SpeedBowled/actions/workflows/native-release.yml)

OpenCV runs on the device. The app does not require a login, a Flask server or an internet connection after installation. The [web app](https://speedbowled-downloads.onrender.com/lab/) can also run offline once its files are cached. Getting new releases requires a connection.

## Install

| Platform | File | Instructions |
| --- | --- | --- |
| Android ARM64, Android 7 or later | `*_android-arm64-test.apk` | Open the APK from the official release. This is an evaluation build signed with a temporary debug key. |
| Windows x64 | `*_windows-x64.zip` | Extract all files and launch `speedbowled.exe`. Keep the DLLs and data folder beside it. The portable build is unsigned. Install the Microsoft Visual C++ x64 runtime if required. |

**Before an update**, use **Cameras → Export** to keep a JSON backup outside the app and save a separate copy of any ONNX file. Android builds may have different signing keys and require uninstalling the previous version. Updates and reinstalls can erase profiles and weights. Use **Restore** to merge the backup. Profiles with matching IDs are replaced after confirmation.

## Measure a delivery

1. Choose **Add camera**. Name the profile for the physical lens, zoom and recording mode. Enter the measured ball diameter, initially 7.25 cm.
2. Place the ball centre 1 metre from the camera. Take or import a picture, or import a reference video with the ball in its first frame. Use the same framing as the delivery. Tap the centre and check the ring. Adjust HSV tolerances and tap again if needed. **Enter pixels** also accepts a known focal length in pixels. The app reads frame dimensions from the video.
3. Save. **Analyze** remembers the chosen camera. Select another profile from its dropdown or use **Cameras** to edit, recalibrate or delete a profile. Selecting a profile applies its calibration. Calibration and recording share the last physical lens selected on this device. Use **Change lens** to switch.
4. Record or open a real-time clip, set a time window and analyze it. A tripod, bright light, short exposure and constant-frame-rate H.264 MP4 are good starting points. For moving backgrounds try the slower SIFT option. Inspect plots by tapping, hovering or dragging over an interval. The speed summary excludes the 0.15 seconds on either side of a likely bounce.
5. Keep important source clips separately. In-app captures are temporary. Imported originals stay in place. File limits are 1 GiB per video, 40 MiB per photo, 64 MiB per model and 1 MiB per backup.

Use **Try sample** to run the bundled practice clip without saving a camera profile. Scrub the frame preview and sample the ball's color for this run, or adjust the temporary HSV tolerances. Replay and scrub the detected path, and drag plots to inspect intervals. **Export report CSV** saves the path, speed, swing, bounce timing and bounce measurements, with bounce values on the contact row.

### Calibration and limitations

The one-metre calculation follows [app.py](../app.py). After HSV sampling, masking, morphology and component selection, the measured radius in pixels is
`r = 0.65 × enclosing_radius + 0.35 × sqrt(max(area, 1) / π) + 0.35`.
The focal length in pixels is `2 × r × 1 metre / ball_diameter_metres`. The video determines the aspect ratio. The app scales focal length by the ratio of the longer frame edges, assuming the same field of view along that edge. Manual profiles use the open video or the first video analyzed as their reference. Recalibrate after changes in zoom, lens, crop or digital stabilization.

Colour, motion, shape and track continuity select ball candidates. SIFT can also estimate adjacent-frame motion. The native tracker has its own candidate scoring. Image position and apparent diameter give the 3D position. Finite differences estimate speed and signed horizontal swing. Swing compares the current X/depth heading with the incoming one, ignoring vertical motion. Scrub the white ball path to see measured centers and radii.

### Bounce analysis

Keep the camera level so its vertical axis lines up with gravity. A possible bounce occurs at a low point where the ball changes from descending to rising faster than 0.25 m/s on each side. The app estimates velocity using the contact position and the detection two samples away on each side of the same continuous track. Within 0.12 s it keeps the strongest vertical reversal.

- **Lateral movement** is the change in horizontal heading at contact in degrees. The report shows left or right from the camera's viewpoint. If horizontal speed on either side is at most 0.25 m/s, the direction is unavailable.
- **Coefficient of restitution (e)** is the vertical speed after contact divided by the vertical speed before contact. Both are positive magnitudes in m/s.
- **Bounce drop from pitch** is `100 × (1 − e²)` percent. For example, if the vertical speed falls from 2 m/s to 1 m/s, e is 0.5 and the drop is 75%. A negative result means the estimated rebound speed exceeded the incoming speed.

The report warns when e falls outside 0–1. This may be due to insufficient sampling or video resolution.

Tiny or blurred balls, other objects of similar colour, shake and inaccurate FPS can substantially distort results. Validate against a known reference before relying on the readings.

## Training

Open **Improve your app** in Analyze or Model. The starter is a bundled CNN trained on generated cricket-ball examples. OpenCV supplies every candidate. The model can rank candidates and refine measurements. Switch off model assistance in Model for a baseline.

1. Open a recording and step or jump to a frame. Tap the ball, tap its center in the enlarged view and then tap the edge. Check the ring before saving. Use a separate video for Validation.
2. Train a copy of the starter or an imported SpeedBowled model. Compare the errors, then apply or discard. Export a model to move it between devices. The starter is selected at launch, so choose your trained copy again after restarting.
3. Export labels for the optional external trainer. A ZIP contains PNG crops and a CSV. Keep original clips separately. Clearing app data or uninstalling can remove labels and models.

See the [model, limits and benchmark](../models/README.md) for the architecture, GPU paths, numerical results and evaluation procedure.

### Optional external training

The original Python trainer produces a three-output localization model from scratch. With an exported dataset, extract the ZIP and use its CSV in step 3. For a hand-prepared dataset follow all steps below.

1. Collect square crops centred on the classical detection, with side length `max(16, round(4 × detected_radius))` pixels. Hand-label the true centre and radius. Keep whole deliveries and recording sessions in separate splits. Include motion blur, different ball colours, lighting and distances.
2. Put the following CSV header and your labels in `labels.csv`. File names are relative to the CSV. For a crop of side S, use `dx = x/S − 0.5`, `dy = y/S − 0.5` and `radius = r/S`. The origin is the top left. The example rows show the format.

```csv
image,dx,dy,radius,split
session_a/frame_003.png,0.03,-0.02,0.24,train
session_b/frame_107.png,-0.01,0.04,0.26,val
```

3. In a Python 3.12 environment on a laptop or training machine, install a PyTorch build suitable for the CPU or GPU. From the native folder run

```sh
python -m pip install "torch>=2.6" pillow onnx
python tool/train.py labels.csv --epochs 25 --output refiner.onnx
```

The trainer selects CUDA when available and exports the checkpoint with the lowest validation mean absolute error. The output is a single ONNX file, opset 13. The expected input is RGB float32, NCHW `[1,3,64,64]`, scaled to 0–1. Output is float32 `[1,3]` in the order `dx, dy, radius`. Centre offsets must be within ±0.25 and radius within 0.025–0.49. The app retains the classical result for out-of-bounds crops and implausible predictions.

4. Copy the trusted model onto the device, select **Model → Import ONNX**, then compare the same clips with refinement on and off. The model file is stored locally. Enable it again after restarting. A smoke test checks compatibility, not accuracy or safety. Use only models you created or trust.
5. Evaluate on unseen sessions with reference speeds. Compare speed error in km/h, detection coverage, centre and radius errors, bounce timing and processing time per frame. Select weights using the validation split and report the final metrics on an independent test split.

## Build from source

Use Flutter 3.50.3 stable, Python 3.12 and CMake. Run the following commands inside `native` on the appropriate build host. The first build downloads dependencies. The preparation script verifies a pinned OpenCV SDK checksum, then writes a machine-specific SDK path at the end of `pubspec.yaml`. Keep that generated section out of commits. See [third-party notices](THIRD_PARTY.md).

**Android** requires JDK 21, Android SDK 36, NDK 28.2.13676358 and Ninja.

```sh
python tool/prepare.py android
flutter pub get --enforce-lockfile
flutter build apk --release --target-platform android-arm64
```

The APK is in `build/app/outputs/flutter-apk/`.

**Windows** requires Visual Studio 2022 with Desktop development with C++. In PowerShell run

```powershell
python tool/prepare.py windows
flutter pub get --enforce-lockfile
flutter build windows --release
Copy-Item .deps/windows/sdk/ffmpeg/bin/*.dll build/windows/x64/runner/Release/ -Force
Copy-Item .deps/windows/notices build/windows/x64/runner/Release/ -Recurse -Force
```

**Local checks** use Linux x64 with CMake, a C++ toolchain, patchelf, Flutter, Node 24 and a Python virtual environment. From the repository root run

```sh
python -m pip install -r requirements.txt onnx
python native/tool/fixtures.py
cd native
python tool/prepare.py linux
flutter pub get --enforce-lockfile
dart analyze lib test tool/parity.dart
flutter test
dart run tool/parity.dart
dart run tool/learn_smoke.dart
node --test test/releases.test.mjs
```

The fixture generator compares calibration against Python, makes a synthetic moving-ball video and writes a constant-output ONNX test graph. These fixtures test the code path only. For each real release, test camera permissions, video import, offline capture and analysis, backup and restore, and model on/off on both target devices.

## Releases

Push the branch with `git push origin main` to publish the website and lab. The [workflow](../.github/workflows/native-release.yml) builds Android and Windows only when a stable version tag is pushed. Previously released downloads keep their original behavior. Use a fresh tag when you are ready to publish native builds with the new labeling and training tool.

For example, if v1.0.4 is still unused and you have pushed the intended commit on main, run the following from the repository root.

```sh
git tag -a v1.0.4 -m "Improve your app"
git push origin v1.0.4
```

Check **Actions → Native release** for both build jobs. The tag sets the published build version. A successful run uploads the APK, the Windows ZIP and SHA-256 checksums to GitHub Releases. Re-run failed jobs for transient failures. Use a new patch version for code fixes.

The [Render static site](https://speedbowled-downloads.onrender.com) serves [site/](../site/) from main. It reads the public GitHub Releases API and lists stable releases with both assets in descending publication order. Each title follows the `speedbowled_v1.0.0` format. Refresh the listing to check for updates. If the request fails, the page can display a previously saved list or link to GitHub directly.

The original Flask service uses the root `render.yaml`. The [static-site blueprint](../render-downloads.yaml) describes a separate static deployment.
