# SpeedBowled

SpeedBowled is a cricket-ball analysis application that estimates bowling speed, horizontal swing, and pitch bounce from a calibrated camera. It provides a browser-based Flask application and an offline Flutter app for Android and Windows.

The measurement pipeline uses camera calibration, HSV colour tracking, motion and shape checks, OpenCV tracking, pinhole 3-D reconstruction, finite differences, and optional ONNX model assistance.

## Try It !
https://speedbowled-downloads.onrender.com/

## Features

### Camera calibration

- Enter a known ball diameter (default: 7.25 cm).
- Calibrate at exactly 1 metre from the camera.
- Upload or capture a calibration image.
- Click the centre of the ball to calculate focal length in pixels.
- Adjust hue, saturation, and brightness tolerances for the ball colour.
- Save separate camera profiles on Android and Windows.
- Import, export, edit, recalibrate, switch, and delete profiles in the native app.

### Delivery tracking

- Record from the device camera or import a video.
- Upload a bowling video through the web app.
- Track candidates using HSV colour masks, motion, contour geometry, tracking history, and optional SIFT.
- Select a time window for native analysis.
- Replay and scrub the detected path in the native app.
- Inspect the tracked centre and radius on individual frames.
- Try the bundled sample clip without creating a camera profile.

### Bowling measurements

- Estimate ball speed in kilometres per hour.
- Measure signed horizontal swing.
- Detect likely bounce events at low points where vertical motion reverses.
- Report lateral movement at bounce.
- Report coefficient of restitution (`e`) and percentage bounce drop from pitch.
- Exclude 0.15 seconds on either side of a bounce from speed summaries.
- Warn when an estimated coefficient of restitution falls outside a plausible 0–1 range.

### Results and graphs

- View speed and swing plots.
- Tap, hover, or drag across native plots to inspect an interval.
- Inspect the measured ball path and bounce timings.
- Export a report as CSV from the native app.
- CSV output includes path positions, speed, swing, bounce timing, and bounce measurements.

### ONNX model assistance

- Enable or disable the bundled starter model.
- Import a compatible ONNX model in the native app.
- Compare OpenCV-only and model-assisted measurements.
- Label candidate frames, train a fitted copy of the selected model, and apply or discard the result.
- Export labels and models for backup or external training.
- Export trained models for use on another device.

### Offline and deployment support

- Run the native app without a server or login.
- Run the offline lab and local training tools from the web bundle.
- Cache the web lab for offline use.
- List GitHub Release downloads through the static download site.
- Deploy the Flask service or static download site to Render.

## Requirements

### Browser and Flask app

- Python 3.12 is recommended.
- Python packages in `requirements.txt`
- A modern browser with camera support for live recording
- A tripod and stable, well-lit setup are recommended

### Android app

- Android 7 or later
- ARM64 device

### Windows app

- 64-bit Windows
- Microsoft Visual C++ x64 runtime if the system requests it

### Building the native app

- Flutter 3.50.3 stable
- Python 3.12
- CMake
- Android: JDK 21, Android SDK 36, Android NDK 28.2.13676358, and Ninja
- Windows: Visual Studio 2022 with **Desktop development with C++**

## Run the web application locally

Open a terminal in this project folder and run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m flask --app app run --debug
```

Open `http://127.0.0.1:5000`.

To run with Gunicorn on a Unix-like host:

```sh
gunicorn app:app --bind 0.0.0.0:8000 --workers 1 --threads 4 --timeout 180
```

The health endpoint is available at `GET /api/health`.

## Operating the browser app

### 1. Calibrate the camera

1. Enter the physical ball diameter.
2. Set the desired HSV tolerances or use the defaults.
3. Put the ball exactly 1 metre from the camera lens.
4. Use the browser camera or upload a calibration photograph.
5. Click the centre of the ball.
6. Continue only after the calibration status reports success.

Keep the same lens, zoom, camera mode, framing convention, and stabilization setting for calibration and analysis. Recalibrate after any change.

### 2. Record or upload a delivery

1. Open the **Record** step.
2. Use the browser camera to record, or upload a video file.
3. Keep the ball and pitch in view for the full delivery.
4. Use a constant-frame-rate, short-exposure recording when possible.

### 3. Analyse the delivery

1. Select **Analyse**.
2. Review the speed graph, swing graph, detected path, and summary metrics.
3. Inspect warning messages and bounce readings for possible measurement problems.

### 4. Improve and test the tracker

Open **Improve your app** to reach the offline lab:

1. Open a clip and move to a frame.
2. Label the true ball centre and edge.
3. Use separate recordings for training and validation.
4. Train a copy of the starter model or import a trusted ONNX model.
5. Compare the result with model assistance on and off.
6. Export labels or models when needed.

The offline lab is served at `http://127.0.0.1:5000/offline/` when the Flask app is running.

## Operate the Android or Windows app

### Install

Download the Android ARM64 APK or Windows x64 ZIP from the official [Downloads](https://speedbowled-downloads.onrender.com) page.

On Android:

1. Open the downloaded APK.
2. Allow installation only if prompted and trusted.
3. Launch SpeedBowled.

The evaluation APK is signed with a temporary debug key.

On Windows:

1. Extract every file from the ZIP.
2. Keep the executable, DLLs, and data files together.
3. Launch `speedbowled.exe`.

The Windows build is portable and unsigned.

### Create a camera profile

1. Open **Cameras**.
2. Select **Add camera**.
3. Enter a name for the physical lens, zoom, and recording mode.
4. Enter the ball diameter.
5. Place the ball 1 metre from the camera.
6. Take or import a calibration photo, or import a reference video.
7. Tap the ball centre and inspect the fitted ring.
8. Adjust HSV tolerances if the ring or detected colour is wrong.
9. Save the profile.

Use **Enter pixels** if a known focal length in pixels is already available.

### Analyze a delivery

1. Open **Analyze**.
2. Select the camera profile used for the recording.
3. Record a new clip or open an imported video.
4. Set the start and end time.
5. Select **Analyze delivery**.
6. Review the detected path, speed, swing, bounce, and plots.
7. Drag, hover, or tap plots to inspect individual intervals.
8. Select **Export report CSV** to save the measurements.

Use **Try sample clip** to test the app without saving a profile.

### Manage profiles

In **Cameras**, use the available actions to:

- Add or edit a profile.
- Recalibrate a profile.
- Switch the active lens.
- Delete a profile.
- Export all profiles to JSON.
- Restore profiles from a JSON backup.

Before updating or reinstalling, export the profiles and save ONNX model copies separately. Android or Windows updates may replace local storage or profiles.

### Model settings

Open **Model** to:

- Enable or disable model assistance.
- Import an ONNX model.
- Export the active model.
- Open the local training and labeling workflow.

The starter model is selected on launch. Model selection may need to be repeated after restarting.

## ONNX model format

SpeedBowled accepts a model with:

- Input: RGB float32 tensor in NCHW `[1, 3, 64, 64]`
- Values: normalized from 0–1
- Output: float32 `[1, 3]`, containing:
  - `dx`
  - `dy`
  - normalized radius
- Optional fourth output: ball confidence logit

The centre offsets must remain within `±0.25`; normalized radius must be between `0.025` and `0.49`.

Only import models created or trusted by the operator. Model assistance cannot repair an HSV mask that excludes the actual ball.

## Build from source

### Offline lab

From the project root:

```powershell
python -m pip install -r requirements.txt
python -m pip install onnx torch pillow
python native/tool/fixtures.py
```

### Native SDK setup

From the `native` folder:

```powershell
python tool/prepare.py windows
flutter pub get --enforce-lockfile
flutter build windows --release
```

After the Windows build, copy FFmpeg DLLs and third-party notices beside the generated executable:

```powershell
Copy-Item .deps/windows/sdk/ffmpeg/bin/*.dll build/windows/x64/runner/Release/ -Force
Copy-Item .deps/windows/notices build/windows/x64/runner/Release/ -Recurse -Force
```

For Android ARM64:

```sh
cd native
python tool/prepare.py android
flutter pub get --enforce-lockfile
flutter build apk --release --target-platform android-arm64
```

The Android APK is created at `native/build/app/outputs/flutter-apk/app-release.apk`.

### Native checks

```sh
cd native
python tool/prepare.py linux
flutter pub get --enforce-lockfile
dart analyze lib test tool/parity.dart
flutter test
dart run tool/parity.dart
dart run tool/learn_smoke.dart
node --test test/releases.test.mjs
```

## External model training

For an external trainer, create a dataset with square crops centred on classical detections. The crop side should be `max(16, round(4 × detected_radius))`.

Use this `labels.csv` format:

```csv
image,dx,dy,radius,split
session_a/frame_003.png,0.03,-0.02,0.24,train
session_b/frame_107.png,-0.01,0.04,0.26,val
```

- `dx = true_x / side - 0.5`
- `dy = true_y / side - 0.5`
- `radius = true_radius / side`
- The CSV origin is the top-left of the crop.
- Keep different recordings and sessions in separate train, validation, and test splits.

From a Python 3.12 training environment:

```sh
python -m pip install "torch>=2.6" pillow onnx
python native/tool/train.py labels.csv --epochs 25 --output refiner.onnx
```

Evaluate on unseen sessions against an independent speed reference. Compare:

- Speed error
- Detection coverage
- Centre and radius error
- Bounce timing
- False tracks
- Processing time

Crop accuracy alone does not prove that speed or bounce measurements are accurate.

## Deployment

The repository includes two deployment configurations:

- `render.yaml` deploys the Flask web service.
- `render-downloads.yaml` deploys the static `site` directory.

The Flask service is deployed with:

```sh
pip install -r requirements.txt
gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180
```

Its health check is `/api/health`.

## Releases

Native releases are published by pushing a stable semantic version tag:

```sh
git tag -a v1.0.4 -m "Improve your app"
git push origin v1.0.4
```

The GitHub workflow validates the tag, builds the Android ARM64 APK and Windows x64 ZIP, generates SHA-256 checksums, and publishes a GitHub Release.

Use a new patch version for fixes and test exported profiles and ONNX models before updating.

## Measurement limitations

Results depend on accurate calibration and stable camera settings. Accuracy can be reduced by:

- Small or blurred ball images
- Low FPS or inaccurate frame timestamps
- Camera shake or rolling shutter
- Motion blur
- Similar-colored objects
- Incomplete or changing ball visibility
- Incorrect 1-metre calibration
- A changed lens, zoom, crop, or stabilization mode
- A non-level camera affecting bounce calculations

Always validate against a known reference before relying on production measurements.
