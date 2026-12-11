# Changelog

All notable changes to AetherML are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.6] - 2026-12-12

### Added
- **Standalone Single-Model APK Export (On-Phone + Laptop CLI):** Turn any verified model into a dedicated, installable offline Android APK that runs side-by-side alongside AetherML without QR setup:
  - **On Android (`ApkExporter`, `AxmlPatcher`, `ApkV2Signer`, `StandaloneConfig`):** Tap **Export standalone APK** on Home or **Projects**, customize the app title, optionally include Benchmark & Evaluation tools, and **Save APK** or **Share APK** via `FileProvider`.
  - **Laptop CLI (`aether export-apk` & Python `export_standalone_apk`):** Repackage any `.py` AppSpec or `.aether` bundle cleanly in pure Python with zero Android SDK or Gradle required.
- Automatic unused runtime stripping when exporting standalone APKs: removes LiteRT native libraries (~4.5 MB saved) for ONNX pipelines and ONNX Runtime native libraries (~18.5 MB saved) for LiteRT pipelines, with 16 KB `.so` alignment (Android 15 ready) and APK Signature Scheme v2 signing.
- Pure-Java and Python tests in `ApkExportTest.java`, `tests/test_java_parity.py`, and `tests/test_native_sdk.py` verified against `apksigner verify`.

## [0.8.5] - 2026-12-11

### Added
- Exposed `aether.__version__` and `aether --version` / `-V` on the CLI.
- Enabled `aether eval` directly on packaged `.aether` bundles (reconstructing native ONNX/LiteRT `AppSpec` pipelines cleanly) alongside `.py` specs.
- Added image and audio batch test-set evaluation (`manifest.csv` + relative media files in folders or `.zip` datasets) across both Python SDK/CLI (`aether eval`) and Android (`Evaluate test set` ZIP picker).
- Added desktop-vs-phone comparison (`compare_reports`, `aether diff` / `aether compare`) to inspect regression/classification accuracy drift, latency speedup, and RSS memory side-by-side.
- Added an in-flight **Cancel evaluation** button and Back-key cancellation for long Android test-set evaluations, plus a `v0.8.5` header badge (`versionCode 8`).

### Fixed
- Parsed RFC 4180 multiline quoted CSV cells properly in `aether/eval.py` via `io.StringIO` (matching Android `CsvTable.java`).
- Recorded non-finite (`NaN`/`Inf`) predictions per row in Python `evaluate_spec` instead of aborting the whole dataset, matching Android.
- Updated stale `pip install -e .[preview]` hints in `aether/preview.py`.

### Changed
- Extracted `LibraryScreens.java` and `EvaluationController.java` out of `MainActivity.java` for cleaner modular maintenance.
- Updated docs, landing page hardware/APK telemetry, and GitHub Actions workflows to Node 24-native action major versions.

## [0.8.4] - 2026-12-11

### Added
- Tabular CSV test-set evaluation across Python SDK (`AppSpec(..., eval_set=...)`, `AppSpec.evaluate()`, `evaluate_spec`), CLI (`aether eval`), and Android (`Evaluate test set`) with regression (MAE, RMSE, R², max error, mean bias) and classification (accuracy, macro-F1, per-class metrics, confusion matrix) summaries.
- Interactive radio-button target-column picker with sample CSV values on Android when a test CSV's label column name differs from the output name.
- Direct `Export result as JSON` button on the Android live result screen with contextual filenames (`aether-run-*`, `aether-benchmark-*`, `aether-eval-*`) and in-memory fallback.

### Changed
- Overhauled Android result display boxes, timing breakdown, safe-area system bars, compact 360dp layouts, and QR scan viewfinder.

## [0.8.3] - 2026-12-11

### Added
- Accept `"float"`, `"int"`, `"bool"`, and `"str"` string aliases for `Input(..., kind=...)` while keeping `"number"`, `"integer"`, `"toggle"`, and `"text"` as the internal manifest wire types.

## [0.8.2] - 2026-12-11

### Changed
- Added `AppSpec` and `SpecError` as the canonical SDK classes (with `app = AppSpec(...)` in `aether init` and examples) to avoid colliding with `sklearn.pipeline.Pipeline`.
- Updated CLI (`aether check`, `package`, `run`, `serve`, `preview`, `preflight`) to load `app`, `spec`, or legacy `pipeline` from `.py` spec files.
- Retained `Pipeline`, `PipelineError`, `check_pipeline`, and module variable `pipeline` as backwards-compatible aliases.

### Added (since 0.8.0)
- Multi-model pipeline chaining (multiple `OnnxModel` or `LiteRTModel` steps per pipeline).
- Native `DetectBoxes` op (`detect_boxes`) with greedy per-class NMS and `Output(..., view="boxes")` + Android bounding-box overlay rendering.
- Native `TextTokenize` op (`text_tokenize`) for WordPiece and whitespace tokenization on both `onnx` and `litert` runtimes.
- Native `AudioPreprocess` op (`audio_preprocess`) + `Input(..., kind="audio")` with deterministic PCM16 WAV decoding and FFT / log-mel spectrogram computation.
- CLI `aether init` project scaffolder and `aether serve --watch` hot-reload server mode.
- Android runtime controls for inference thread count (`1`, `2`, `4`, `Auto`) and accelerator (`CPU`, `NNAPI` with safe CPU fallback).
- Android built-in 20-run warm benchmark mode (`Benchmark 20x`) reporting cold, min, p50 median, p95, max, mean, and throughput.
- Android process memory telemetry (`VmRSS`, `VmHWM` peak RSS, delta, and native heap) recorded per run.
- Live camera capture (`Take photo` via `FileProvider`) alongside gallery selection for `Image` inputs.
- Upgraded `ScanActivity` from legacy Camera1 to `Camera2` (`YUV_420_888` luminance streaming).
- Opt-in Gradle `-PaetherAbis=arm64-v8a,x86_64` override for Android Emulator builds.
- OSS repository docs & templates (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, issue/PR templates, CI pip caching, and automated APK release workflow).

## [0.8.1] - 2026-12-06

### Fixed
- Added `numpy>=1.26` to core package dependencies so `pip install aether-mobile` imports and runs CLI commands cleanly without extra flags.

## [0.8.0] - 2026-12-05

### Added
- Native ONNX Runtime (`1.20.0`) and Google LiteRT (`1.4.2`) Android companion APK (~23.4 MB signed ARM64, zero embedded Python).
- Deterministic pure-Python / pure-Java native ops (`ImagePreprocess`, `TabularFeatures`, `AffineValues`, `MathTransform`, `OneHotEncode`, `Classify`, `ExtractScalar`) verified with cross-language JVM parity tests.
- Single-command `aether serve` with terminal QR output and `aether://import` Android deep-linking + client-side `open.html` handoff.
- Android SoC chip, core count, and RAM telemetry on the Home screen, Run Details, and JSON run exports.
- Documentation site (`site/index.html`, `site/docs.html`, `site/open.html`).
