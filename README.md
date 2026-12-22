<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="site/assets/logo-mark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="site/assets/logo-mark-light.svg" />
    <img src="site/assets/logo-mark-light.svg" width="56" height="56" alt="AetherML logo" />
  </picture>
</p>

# AetherML

Export your model to **ONNX (`.onnx`)** or **LiteRT (`.tflite`)**, declare your screen & preprocessing in Python, scan a QR code, and benchmark real native mobile latency offline on Android.

AetherML bundles **ONNX Runtime (`1.20.0`)** and **LiteRT (`1.4.2`)** inside one lightweight Android companion app (~25.0 MB) — no Chaquopy, no embedded Python, and no APK rebuilds when iterating on models.

## Quickstart

Requires Python 3.11+ and an ARM64 Android phone running Android 7.0+ (API 24+).

```bash
pip install aether-mobile
# Optional desktop extras for ONNX / scikit-learn conversion:
pip install "aether-mobile[onnx,sklearn]"
```

From a clean folder or checkout:

```bash
# Scaffold a starter project (train.py + app.py)
aether init my_project --runtime onnx --kind tabular

# Or run the bundled examples
python -m examples.train_models
aether serve examples/delivery_time.py --watch
```

`aether serve` checks mobile compatibility, verifies desktop reference examples, packages a temporary `.aether` bundle, starts a pinned local HTTPS server, and prints the QR code in your terminal (add `--watch` to auto-reload on code or model edits).

- **With an install/handoff web link for first-time phone users:**
  ```bash
  aether serve examples/delivery_time.py --app-url https://jaykay73.github.io/aetherml/open.html
  ```
- **Check, package, evaluate, or compare:**
  ```bash
  aether --version
  aether check examples/delivery_time.py
  aether package examples/delivery_time.py -o .work/delivery.aether
  aether eval examples/delivery_time.py test.csv --target price -o desktop_eval.json
  aether diff desktop_eval.json phone_eval.json
  aether export-apk examples/delivery_time.py -o delivery-estimator.apk --icon icon.png --accent-color "#0F766E"
  ```

In **AetherML** on Android, scan the Camera2 QR scanner (or open a saved `project-qr.png`) and confirm the download. Once installed, the project runs 100% offline with all 18 deterministic native pre/post-processing ops (including `CTCDecode`), compares reference examples against desktop expectations, supports configurable thread counts and CPU/NNAPI delegates, runs single-tap `Benchmark (20×)` percentiles (`cold`, `min`, `median p50`, `p95`, `max`) as well as batch **`Evaluate test set`** (CSV or media `.zip`, with live cancellation), captures live camera test photos or image/WAV inputs, renders object detection bounding boxes (`DetectBoxes` / `view="boxes"`), translucent segmentation masks with class coverage (`SegmentMask` / `view="mask"`), pose keypoint skeletons (`DetectKeypoints` / `view="keypoints"`), and NER token labels (`TokenClassify` / `view="tokens"`), records peak RSS memory & SoC telemetry, exports JSON run/evaluation reports directly from the result screen (`Export result as JSON`) or Run History, and can package any loaded model as its own **standalone shareable APK** (`Export standalone APK`) with custom icon & accent theme, a clean consumer result view (with telemetry collapsed under **Technical details**), and the unused runtime stripped (~20.5 MB ONNX / ~6.5 MB LiteRT + model).

## Examples

- [examples/delivery_time.py](https://github.com/Jaykay73/aetherml/blob/main/examples/delivery_time.py) — scikit-learn `DecisionTreeRegressor` exported to `.onnx` with `AffineValues`, `TabularFeatures`, and `ExtractScalar`.
- [examples/house_price/app.py](https://github.com/Jaykay73/aetherml/blob/main/examples/house_price/app.py) — Washington State house price stacking regressor exported to `.onnx` (~287.5 KB, 14 mixed categorical/numeric inputs) with a bundled 908-row `eval_set="test.csv"`.
- [examples/customer_tier_onnx.py](https://github.com/Jaykay73/aetherml/blob/main/examples/customer_tier_onnx.py) — scikit-learn `ColumnTransformer` + `RandomForestClassifier` baked into one `.onnx` file (`choice`, `int`, `float` inputs).
- [examples/shapes_onnx.py](https://github.com/Jaykay73/aetherml/blob/main/examples/shapes_onnx.py) — PyTorch CNN exported to `.onnx` with `ImagePreprocess` (`NCHW` + ImageNet normalization) and `Classify` (softmax + scores).
- [examples/shapes_litert.py](https://github.com/Jaykay73/aetherml/blob/main/examples/shapes_litert.py) — Keras CNN exported to `.tflite` with `ImagePreprocess` (`NHWC` + scaling) and `Classify`.

## Repository Layout

```text
aether/      Python SDK, native op specs, compatibility checker, and `aether` CLI
android/     Native Android app (ONNX Runtime + LiteRT + pure-Java NativeOps)
benchmarks/  Frozen `house_price.aether` bundle, guide, and device benchmark results
examples/    Model training script and runnable Python app specs
site/        Static APK download, docs, and client-side `#aether://import` handoff pages
tests/       SDK unit tests, cross-language JVM parity tests, and phone verification
```

## Building the Android App & Running Tests

```bash
# Python SDK & cross-language JVM parity tests (requires JDK 17+)
python -m unittest discover -s tests -v

# Android APK build & lint (requires Android SDK 35 + Gradle 8.11.1)
gradle -p android assembleDebug lintDebug

# Optional: include x86_64 emulator ABI alongside arm64-v8a
gradle -p android assembleDebug -PaetherAbis=arm64-v8a,x86_64
```

Python app specs execute on your computer when loaded (`aether check`, `aether package`, `aether serve`). Only load `.py` specs you trust, or inspect an untrusted `.aether` archive as data with `aether check project.aether --json`.

See the [Online Documentation](https://jaykay73.github.io/aetherml/docs.html) ([site/docs.html](https://github.com/Jaykay73/aetherml/blob/main/site/docs.html)), [COMPATIBILITY.md](https://github.com/Jaykay73/aetherml/blob/main/COMPATIBILITY.md), [SECURITY.md](https://github.com/Jaykay73/aetherml/blob/main/SECURITY.md), and [LICENSE](https://github.com/Jaykay73/aetherml/blob/main/LICENSE) (Apache-2.0).

## Support

AetherML is free and open source under Apache-2.0. If it helps you test and ship on-device models, you can support ongoing development and test hardware by [donating as little as $2](https://myhappr.com/aether).
