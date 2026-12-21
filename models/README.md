# SpeedBowled starter and evaluation

The starter is an **assistant to the OpenCV tracker**. A frame with no plausible OpenCV circle produces no model detection. Labeling works on any decoded frame, including those the tracker missed. Training can improve estimates when a similar region is proposed later. It cannot repair a mask that always excludes the ball.

## What was measured

The browser test ran the production worker on three generated 480 × 270 VP8 clips at 48 fps, with the same HSV settings and CPU processing in both runs. The test used a known position and radius for every frame. The motion, color, noise, background and exposure are controlled. Each clip contains one red ball. All 144 frames were tracked in both runs, so the difference in coverage is zero. The model refined 131 measurements. A separate color-mismatch check rejected the clip with model assistance enabled.

| Clip | Center error, CV → assisted (px) | Radius error, CV → assisted (px) | Refined |
| --- | ---: | ---: | ---: |
| Sharp | 0.182 → 0.233 | 0.259 → 0.138 | 45 / 48 |
| Shaded | 0.510 → 0.200 | 0.289 → 0.223 | 45 / 48 |
| Blurred | 0.855 → 0.695 | 1.402 → 1.001 | 41 / 48 |
| **All** | **0.515 → 0.376** | **0.650 → 0.454** | **131 / 144** |

Mean Euclidean center distance fell 27.1% and mean absolute radius error fell 30.2% in this test. **Sharp footage showed a slight center regression.** A learned correction can add noise to a good OpenCV circle. These three synthetic deliveries share a trajectory. They cannot establish real-world accuracy, detection recall in crowds, speed error in km/h or any GPU speedup. See [raw video results](video-test.json).

The starter was trained in PyTorch for 20 epochs with 18,000 synthetic crops, using a separate 1,200-crop validation split to select the checkpoint. The generator varies ball colors and seams, illumination, background texture, focus, motion blur, compression, scale and distractors. On a different seed with 1,200 positive and 600 negative crops, the raw model had 1.34 px mean center error and 0.62 px mean absolute radius error on positive 64 × 64 crops. At a classifier threshold of 0.50 it had 93.1% positive recall and 80.2% specificity. The raw regressor and classifier numbers describe preselected synthetic crops, before runtime confidence checks and blending. The baseline in [the crop results](starter-test.json) is the nominal centered 16 px circle. Use the video table for comparisons against OpenCV.

## How the hybrid tracker works

1. HSV, motion, contour geometry and tracking history generate and filter proposals. Only the best three eligible candidates are considered. The tracker skips candidates that cannot beat the current result even with the maximum bonus.
2. For each proposal the app crops a square with side `max(16, round(4r))`. The network takes RGB float32 NCHW `[1,3,64,64]` normalized to 0–1. Three strided convolution/ReLU pairs and a 64-unit hidden layer feed a linear output layer. It predicts center offsets relative to the crop center and radius, all divided by the crop side, plus an optional ball logit.
3. A valid four-output prediction gets a bonus of `1.25 × sigmoid(logit)` at confidence ≥ 0.65. The contribution to each selected circle is at most 45%, scaled by confidence. Outside-image crops, implausible sizes, offsets above 0.25, invalid values and model errors leave CV in control. Older three-output files can refine the winning circle without reranking.
4. The resulting circles feed the existing camera projection, tracking, speed, lateral swing, bounce, visualizations and CSV. None of these measurements is predicted directly by the network.

**Acceleration.** The web worker can use WebGPU for masks and the supported CNN's convolutions and hidden layer. It checks the initial accelerated prediction against OpenCV DNN and switches to CPU on mismatch or device failure. Other compatible graphs use CPU. The native app requests an OpenCL target when exposed by the OpenCV SDK, device and driver. OpenCV can still run unsupported layers on CPU. Native model work runs in Dart isolates. The small regression solve and downstream kinematics use the CPU. GPU availability and speed depend on the actual hardware and build.

**Training.** Each saved circle creates five 64 × 64 PNG views with controlled scale and translation. The fitted model is a copy of the selected ONNX. The final three localization rows and their biases are trainable (195 parameters). With feature matrix H, including a constant, and target residual E, solve `(HᵀH + 0.08 n I) Δ = HᵀE` on n training views. The feature extractor and scoring output stay fixed. The app patches only those rows, checks the output and reports crop errors before you apply a copy. It uses validation crops only for scoring. One labeled frame can exercise the workflow but is a poor basis for changing a production model.

The bundled network and matching SpeedBowled trainer exports support this fitting method. Arbitrary detectors such as YOLO require different preprocessing, outputs and training code. Only open trusted models. A successful file check cannot establish accuracy or trustworthiness.

## Reproduce the checks

From the repository root, install Python packages in a virtual environment and install FFmpeg separately for video generation. Run the HTTP server in another terminal.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

```sh
npm install --no-save --package-lock=false playwright
npx playwright install chromium
node --test tests/*.mjs native/test/releases.test.mjs
node tests/browser.cjs
node tests/improve.cjs
python -m pip install numpy opencv-python-headless
python tests/video_fixture.py .fixtures
node tests/benchmark.cjs http://127.0.0.1:8000/ .fixtures
```

For the native checks use the [native build prerequisites](../native/README.md). After preparing the SDK in `native/`, run `flutter test` and `dart run tool/learn_smoke.dart`. The smoke test checks seek, a training/validation code path on two frames of a single sample, dataset ZIP integrity, and model reload. It does not measure generalization. The handoff was checked with Linux OpenCV, Flutter widgets and Chromium on CPU and software WebGPU. Test a real Windows build and Android device before public distribution.

To regenerate both starter files and the crop report, install PyTorch, ONNX, NumPy and OpenCV in your training environment. From the repository root run `python native/tool/train_starter.py`. CUDA is used if available. This overwrites both starter assets. Bump the service worker revision and native starter filename after changing the starter, then repeat the video benchmark. Exact results may vary by library and hardware.

## Test with your own deliveries

Keep training, validation and final test recordings separate, ideally from different sessions. The app groups labels by a sampled file fingerprint. Cuts or re-encodes may look like new clips. Check the group yourself. Freeze the camera profile, trim, color and tolerances. Run the same unused deliveries with assistance off and on. Compare detection coverage, center distance, absolute radius error, false tracks and bounce timing. Use an independent speed reference to evaluate bowling speed. A smaller crop error alone cannot establish a better speed estimate.
