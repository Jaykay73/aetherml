# Changelog

All notable changes to AetherML are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.7] - 2026-12-20

### Added
- **Consumer Standalone Result UX & Branding (`--icon`, `--accent-color`):** Standalone APKs without `--show-dev-tools` now present a clean consumer result card with a collapsed **Technical details** drawer, optional custom launcher icon (replaces all 12 density/adaptive icon PNGs), and custom accent theme color in both CLI (`aether export-apk`) and Android on-phone export (#31).
- **Washington House Price Predictor Example:** Added `examples/house_price/` ONNX regression pipeline, test set (`test.csv`), and documentation (#30).
- **Explicit `Example` Tolerances:** Added `abs_tol` and `rel_tol` parameters on `Example` in Python and Android `PipelineRunner.java` so regression checks can specify absolute error bounds cleanly (#38).
- **PR CI Guardrails:** Added automated GitHub Actions PR verification (`python-and-jvm`, `android`, `packaging-and-export`, and strict Playwright/axe `site-check`) (#27, #36).

### Security
- **Template APK Signature & Certificate Pinning (`PY-1`):** `aether export-apk` now verifies APK Signature Scheme v2 content digests, cryptographic signatures, and the pinned official AetherML publisher certificate SHA-256 fingerprint on downloaded and cached template APKs, enforces a 128 MiB download cap, and removes the mutable `/releases/latest/` fallback (#40).
- **ZIP Bomb & Symlink Protection (`PY-2`):** Bundle verification and evaluation now enforce actual decompressed byte caps (`_read_bounded`), a 1,024-entry archive cap, and reject ZIP symlinks in `aether/bundle.py` and `aether/eval.py` (#39).

### Fixed
- **Android 15 Edge-to-Edge Insets & System Bars (`A-UI-1`):** Migrated `MainActivity` and `ScanActivity` to `WindowInsetsCompat` (`systemBars | displayCutout | ime`) across all 4 edges and `WindowInsetsControllerCompat` for both status and navigation bar contrast (#43).
- **Consumer Standalone `Run details` Parity (`A-UI-2`):** `LibraryScreens.showRun()` now respects consumer standalone mode, hiding dev hardware telemetry, Bundle SHA-256 chip, and JSON export while collapsing technical details (#42).
- **Audio Resampling 32-Bit Overflow (`A-CORE-1`):** Widened `nFrames * targetSampleRate` to 64-bit `long` in `NativeOps.decodeWavPcm16` so >3.1s 44.1 kHz clips resample accurately instead of truncating to silence (#41).
- **`aether serve --watch` Reload Crash (`PY-4`):** Isolated spec module loading and compiled fresh from source bytes so hot-reloading never collides with `sys.modules` or stale `.pyc` caches (#37).
- **`house_price` Example Tolerance (`PY-5`):** Switched `examples/house_price/app.py` from `tolerance=5.0` to `abs_tol=5.0` (#38).
- **Website, Docs & Accessibility:** Restored canonical Apache 2.0 license (#14), fixed `ImagePreprocess.size` `(height, width)` order (#35), fixed duplicate `.bench-note` blocks (#32), fixed `404.html` layout & root-relative paths (#33), eliminated mobile navbar overflow (#34), and shipped WCAG AA contrast, focus indicators, ARIA tabs, and mobile responsive cards (#16–#26).
- **Dependencies:** Updated `com.google.zxing:core` to `3.5.4` (#28).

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
