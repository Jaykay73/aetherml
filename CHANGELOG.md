# Changelog

All notable changes to AetherML are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
