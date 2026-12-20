# SpeedBowled

[Website and downloads](https://speedbowled-downloads.onrender.com/) · [Delivery lab](https://speedbowled-downloads.onrender.com/lab/) · [Android and Windows](native/README.md)

SpeedBowled estimates a cricket ball’s speed, left–right swing and bounce characteristics from a single video. The website and the installable browser app both live in `site/`. A browser runs the video pipeline locally. The lab has no account, API key, CDN, build step or upload endpoint.

## Run this checkout

From the repository root, run the following with Python 3.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open [the local website](http://127.0.0.1:8000/) and select **Open web app → Try sample clip → Analyze delivery**. The synthetic practice clip exercises the same tracker as an imported file. Use localhost or HTTPS so workers, the offline cache and camera permissions work. Opening the HTML files directly from a disk bypasses the server and will fail.

On a phone, open the HTTPS site in a normal browser profile. Wait for **Offline ready** inside the lab. Install it from the browser menu where supported or bookmark the lab. Switch to airplane mode, reopen the lab in that profile and test the sample before going to the field. The website includes installation, recording and calibration instructions. GitHub release checks and binary downloads need a connection.

## Publish from this Git checkout

This checkout includes the original history, existing release tags and a local commit on `main`. In the extracted SpeedBowled directory, check the remote and push the branch.

```sh
git remote -v
git status -sb
git push origin main
```

The existing Render Static Site should publish `site/` after the push. For a new Render setup, use [render-downloads.yaml](render-downloads.yaml) or choose Static Site, branch `main`, repository root, build command `test -f site/lab/index.html` and publish directory `site`. The separate [render.yaml](render.yaml) serves the original Flask app. The browser lab works without Flask. Verify that the live homepage shows **Open web app** and that the lab can run offline.

For later changes, add new offline assets to [the service worker](site/sw.js) and change its cache revision when files change. The next cache installs in full before activation. Close existing tabs and reopen to pick up an update. Browser storage belongs to one origin and profile. Localhost cameras will need to be exported and restored on the hosted site.

Pushing a new stable Git tag such as `v1.0.3` starts the [native release workflow](.github/workflows/native-release.yml). Check the next unused version first. The homepage lists complete releases with both the ARM64 test APK and x64 ZIP, newest first. Old binaries retain the behavior from their own tags. Android builds can have different test keys. Export camera settings and keep original model files before updating. If Windows blocks the unsigned portable app, use the web app with system protection enabled.

## Measure a real delivery

1. Mount the camera upright, level and still, looking along the pitch from a protected position. Use high resolution, bright light, short exposure and preferably 60–120 fps. Preserve the real-time playback rate. Avoid panning, digital zoom and changing stabilization crops.
2. Choose **Add camera**. Measure the ball diameter in centimetres. Place the ball center 1 metre from the lens. Use a photo or video frame in the same mode and tap the center. Check the outline before saving. You can also enter a known focal length in pixels. The app reads the frame dimensions from the video.
3. Open or record one delivery. The app remembers the selected profile and recording device. Trim the analysis window. Pause on the ball and sample its color if needed. Adjust the HSV tolerances for bright or dark conditions.
4. Analyze. Replay the white ball path, drag its time slider or tap a ring. The red ring is the current detection. Earlier rings show the apparent radius at each center. Check for lost frames and radius jumps. Drag a metric chart to see interval statistics. Export CSV for the full set of detected samples.

The lab remembers camera profiles and selection in localStorage. **Export** and **Restore cameras** use the native JSON format. Site data removal, eviction, private browsing and reinstalls can cause data loss. Save important clips independently. In-app recordings are silent and temporary.

## What the numbers mean

- **Calibration** follows the original Python implementation. Sample HSV, clean the mask, select the connected component, and compute `r = 0.65 × enclosingRadius + 0.35 × sqrt(max(area, 1) / π) + 0.35`. At 1 m, `focalPx = 2 × r / diameterMetres`. The video determines the aspect ratio. Focal length scales with the longer frame edge, assuming unchanged lens, zoom and field of view along that edge. Manual profiles use the open video or the first video analyzed as their reference.
- **Tracking** uses presentation timestamps, HSV, frame differences, morphology, contour shape, motion prediction and radius continuity. A worker runs OpenCV.js and Mediabunny. WebGPU computes independent per-pixel color and motion masks in parallel. The CPU handles ordered tracking and takes over masking when GPU support fails. Timings depend on browser, adapter and readback costs. The browser targets a stationary camera and omits the optional SIFT path used in the other implementations.
- **Speed** comes from changes in 3D position over time. For pixel center `(u,v)` and radius `r`, the position in metres is `(u−width/2, v−height/2, focalPx) × diameterMetres/(2r)`. Speed uses three observations on each side. Swing needs six on each side. Speed summaries skip ±0.15 s around detected bounces.
- **Horizontal swing** uses straight continuation of the incoming velocity as the expected path. Let `h(v) = atan2(v.x, abs(v.z))`. Swing is `(h(outgoing) − h(incoming)) × 180 / (π × elapsedSeconds)`. Positive means screen right, negative means screen left. Depth sets the forward reference for either camera direction. Vertical velocity is excluded. Straight diagonal travel has zero swing even if speed changes. The signed mean can cancel opposite turns. This is a measured horizontal turn rate. Camera motion, perspective errors, seam movement and deflections can also produce it.

### Bounce analysis

The app looks for a low point where the ball goes from moving down to moving up. It estimates the incoming and outgoing velocities separately, using the contact position and the second detection on either side. Vertical speed must exceed 0.25 m/s in both directions. For candidates within 0.12 s on the same track, the strongest vertical reversal wins.

| Measurement | Calculation |
| --- | --- |
| Lateral movement | Change in horizontal heading at contact, in degrees. Positive means screen right and negative means left. If either horizontal speed is too low to estimate direction, the value is blank. |
| Coefficient of restitution (e) | Vertical speed after contact divided by vertical speed before contact. Both speeds are magnitudes. |
| Bounce drop from pitch | `100 × (1 − e²)`. A drop from 4 m/s to 2 m/s gives e = 0.5 and a bounce drop of 75%. |

The web CSV includes these measurements and both vertical speeds on the contact row only. The `near_bounce` column marks the wider time window excluded from speed summaries. Noise can produce e above 1 and a negative drop. Check the tracking around contact if that happens.

The sample is a functional check. Verify accuracy with independent reference measurements before using results for coaching. Small distant balls, blur, a changed lens or crop, frame-rate conversion and other similarly colored objects can introduce large errors.

## Limits and model support

Use an up-to-date browser with WebAssembly, workers and OffscreenCanvas. Use a playable H.264 MP4 or WebM. The lab uses WebCodecs where available and can seek through browser-decodable clips using packet timestamps. Video is limited to 1 GiB, 9 megapixels per frame and 6,000 frames in one window. For low-memory phones, trim a short 1080p clip first.

A trusted ONNX refiner can be imported from **Tracking settings** and stored in IndexedDB. The user must re-enable it on later visits. It can adjust an existing detection’s center and radius. No trained model is bundled. See [training and tensor format](native/README.md#training). Use only files you trust.

## Verification

Run the dependency-free JavaScript tests on Node 22.12+ and the Python tests after installing the Flask dependencies.

```sh
node --test tests/web.test.mjs native/test/releases.test.mjs
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

For a full browser check, leave the local server above running. In another terminal, run the commands below. Playwright is only a development dependency.

```sh
npm install --no-save --package-lock=false playwright
npx playwright install chromium
node tests/browser.cjs
```

The browser check covers local camera CRUD, JSON transfer, offline reload, importing the sample, CPU tracking, the white path, bounce time and measurements, metric cards and CSV export. To check the GPU path, leave WebGPU enabled in Tracking settings, run the same sample and inspect the backend label. The [native guide](native/README.md) covers Flutter builds and tests.

## Bundled assets

The offline site includes the unmodified [OpenCV.js 4.11.0-release.1 distribution](https://www.npmjs.com/package/@techstark/opencv-js/v/4.11.0-release.1) ([Apache 2.0](site/lab/vendor/opencv-LICENSE.txt)) and [Mediabunny 1.66.8](https://www.npmjs.com/package/mediabunny/v/1.66.8) ([MPL 2.0](site/lab/vendor/media-LICENSE.txt), [source](https://unpkg.com/browse/mediabunny@1.66.8/src/)). Local [Manrope](site/manrope-LICENSE.txt) and [Barlow Condensed](site/barlow-LICENSE.txt) fonts use the SIL Open Font License. The practice video is an original synthetic delivery.
