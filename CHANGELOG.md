# Changelog

All notable changes to AetherML are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-24

### Added
- **26-Second 1080p Explainer & Walkthrough Videos (#84, #85):** Embedded the `aether demo` quickstart video in `README.md` (via GitHub `user-attachments`) and a dedicated trained-model walkthrough (`aether init --from-model` → `aether check` → `aether serve --watch`) in `site/index.html` with full-resolution poster frame and WebVTT captions.
- **Stable v1.0.0 Milestone:** Production/Stable release (`versionCode 14`) consolidating 18 Python/Android-Java parity native ops across tabular, vision, audio, NLP, and INT8 quantization, offline ONNX Runtime `1.20.0` + LiteRT `1.4.2` execution, `aether demo` + `aether init --from-model` + `aether doctor`, real-silicon cross-device benchmarks (Google Pixel 9 & TECNO KM4k), batch CSV/media evaluation + `aether diff`, and one-tap standalone APK export with custom icon and accent branding.

### Changed
- **PyPI & Release Polish:** Upgraded package classifier from `Development Status :: 4 - Beta` to `Development Status :: 5 - Production/Stable`, pointed `Homepage` to `https://aethermobile.pages.dev/`, added `Changelog` to `[project.urls]`, switched `README.md` logo URLs to absolute raw GitHub URLs for PyPI rendering, and added PyPI/Python/CI/License badges.
- **Unified Website Typography (#83):** Standardized the landing page, docs, handoff page, and 404 page on `Inter` + `JetBrains Mono` (code/CLI/tabular metrics only).
- **Compatibility Preserved:** Kept `"target": "android-0.8"` so existing `.aether` bundles (including `aether/demo/house_price.aether` and `benchmarks/bundles/house_price.aether`) remain 100% compatible.

## [0.9.1] - 2026-12-24

### Added
- **First-Time User Experience (FTUE) Overhaul (#79):**
  - **`aether demo` & Built-In Android Demo Model:** Bundled `house_price.aether` inside both the Python wheel (`aether/demo/house_price.aether`) and Android APK assets (`syncDemoBundle`), letting newcomers run an offline ONNX prediction in ~15 seconds without extra ML installs or laptop setup (`Try built-in demo model` on Android). Automatically stripped from standalone exported APKs.
  - **`aether init --from-model`:** Inspects existing `.onnx` / `.tflite` tensor signatures (4D `NCHW`/`NHWC` images, 2D tabular tensors, multi-input scalars, and 2D int text sequences), generates a ready-to-run `app.py` with a verified `Example`, and prints exact `pip install` hints for any missing optional packages.
  - **Offline `.aether` File Import:** Added **Import `.aether` file** (SAF document picker + `content://`/`file://` `ACTION_VIEW` support) in Android so restricted Wi-Fi/firewalls are never a dead end.
  - **`aether doctor [--json]`:** Diagnoses Python version, core/optional deps, demo bundle availability, LAN IPv4 (flagging virtual/VPN adapters), and port `8765`.
- **Cross-Device Benchmark Suite Expansion (#80, #81):** Added authentic **TECNO KM4k (MediaTek MT6769 / Helio, Android 15)** 1T/4T benchmarks and 908-row hold-out evaluations (closing #73) and replaced the landing-page synthetic table with the live **Google Pixel 9 vs. TECNO KM4k** comparison.

### Changed
- **Stock-Camera QR Handoff by Default (#79):** `aether serve` and `aether demo` now default `--app-url` to `https://jaykay73.github.io/aetherml/open.html` (pass `--raw-qr` for strictly offline LAN QRs), warn on virtual/VPN IPv4 adapters, and print a firewall/file-import fallback hint.
- **Human-Readable CLI & Calmer Android UI (#79):** Grouped `aether --help` into core vs. advanced sections, printed clean `Error:` / `Hint:` lines on `stderr` (JSON only with `--json`), exposed exact `Example` mismatch diffs in `aether check`, and separated secondary Android actions under `BENCHMARK & EXPORT`.
- **Website & Docs Accuracy Polish (#78, #81):** Added `site/assets/quickstart-flow.svg` to `README.md` and `site/index.html`, fixed `Output` view typo (`scalar` → `score`), tightened parity wording (`1e-4` numerical parity), added imports to walkthrough snippets, used relative paths in `site/404.html`, and synced `site/docs.html` and `site/open.html`.

## [0.9.0] - 2026-12-22

### Added
- **Tier 1 & Tier 2 Native Preprocessing & Postprocessing Ops (#76):** Implemented full Python/NumPy and Android Java parity across all 18 native ops (8 new ops + extensions across existing ops), compatibility contract checks, JVM parity tests, and physical Android verification:
  - **New ops:** `CombineValues` (`add`/`sub`/`mul`/`div`/`min`/`max`), `OrdinalEncode` (`start`, `unknown_index`), `Quantize`, `Dequantize`, `SegmentMask` (`NCHW`/`NHWC` `argmax` & binary `sigmoid`, RLE + coverage), `DetectKeypoints` (`yx_score`, `xy_score`, `heatmap_nchw`, `heatmap_nhwc`, `skeleton`), `CTCDecode`, and `TokenClassify` (`has_cls`, `ignore_label`).
  - **Expanded existing ops:** `ImagePreprocess` (`color="bgr"`, `fit="center_crop"|"letterbox"`, `pad_value`, `meta_output`), `DetectBoxes` (`image_meta`, `normalized_input` un-letterbox), `Classify` (`activation="none"|"softmax"|"sigmoid"`, 1-logit binary, `multi_label`, `threshold`, `top_k`), `MathTransform` (`exp`, `expm1`, `sigmoid`, `tanh`, `pow`), `AudioPreprocess` (`n_mfcc` orthonormal Type-II DCT), and `TextTokenize` (`mode="bpe"`, `merges`).
  - **New Android output views & overlays:** Added `"mask"` (translucent RLE mask overlay + class coverage bars), `"keypoints"` (skeleton limbs + landmark dots + visible landmarks list), and `"tokens"` (labeled NER entity list) across `schema.py`, `DetectionOverlay.java`, `MainActivity.java`, `ResultViewBuilder.java`, and `PipelineRunner.java`.
- **Cross-Device Benchmark Suite (#69, #74, #75):** Added frozen `benchmarks/bundles/house_price.aether`, benchmark submission guide, device benchmark issue template, and first community submission for **Google Pixel 9 (Tensor G4, Android 17)** by `@Damilarr` (including renamed `google-pixel-9-eval-4t.json`).
- **Docs Dark/Light Mode Toggle (#68):** Added persistent dark/light theme switcher to `site/docs.html` with WCAG AA contrast verification.

### Changed
- Refined hero documentation and GitHub sublinks on `site/index.html` (#67).
- Updated `site/index.html`, `site/docs.html`, `site/open.html`, `COMPATIBILITY.md`, and Android companion app version to `v0.9.0` (`versionCode 12`).

## [0.8.8] - 2026-12-20

### Added
- **AGP 9-Ready Standalone Icon Resolution (`A-CORE-4`):** Both Python (`aether/apk_export.py`) and Android (`ApkExporter.java`) now resolve launcher icon entry paths directly from `resources.arsc`, allowing resource path shortening (`android.enableResourceOptimizations` enabled) without breaking `--icon` replacement (#54).
- **Custom Hex Accent Picker & 48dp Swatch Grid (`A-UI-6`):** Export Standalone APK now displays a 2×4 grid of 48dp ripple targets with TalkBack selected state and a live-synced `#RRGGBB` custom hex input (#60).
- **Release Integrity & CI Matrix (`CI-2`, `CI-3`):** Release workflows now check out the exact requested tag ref, enforce tag/version parity and repo integrity tests, publish `AetherML.apk.sha256`, verify `--min-sdk-version 24`, and run CI across Python 3.11 + 3.13 with `house_price`, `--icon`, `--accent-color`, and LiteRT `.so` stripping coverage (#45, #46).

### Security
- **Standalone Signing Key Hardening (`PY-3`, `A-CORE-5`):** Atomic owner-only (`0o700`/`0o600`) key persistence, synchronized Android identity loading, EC P-256 key/certificate consistency checks with auto-healing, dynamic 25-year certificate validity, and clean `SpecError` wrapping for invalid or encrypted PEM files (#48, #55).
- **`AxmlPatcher` Hardening (`A-CORE-6`):** Added Modified UTF-8 (CESU-8) support for emoji app names, unsigned `long` bounds validation, length overflow guards, and control-character sanitization for `customAppName` (#56).

### Fixed
- **Peak Memory OOM Prevention (`A-CORE-2`):** Eliminated intermediate float/double buffers in image and WAV preprocessing, made `EvalMetrics` `O(C)` for high-cardinality datasets, and enforced streaming `maxRows` caps in `CsvTable` (#52).
- **`LiteRtRunner` Native Leaks & Tensor Validation (`A-CORE-3`):** Closed leaked interpreters on NNAPI/CPU init failures, caught `IllegalStateException`, enforced exact input counts/duplicate checks, and validated buffer bounds and dynamic output shapes (#53).
- **Android UI/UX, Lifecycle & Accessibility (`A-UI-3`–`A-UI-10`):**
  - Serialized `ScanActivity` Camera2 lifecycle and fixed torch state/resource leaks (#57).
  - Handled all 8 EXIF orientations and axis swaps in `DetectionOverlay` (#58).
  - Fixed `TabularForm` TalkBack readout (`setContentDescription` removal on `EditText`), added a visible `Spinner` dropdown chevron, synchronous inline `setError` validation before `RunStore`, and `IME_ACTION_DONE` handling (#59, #63).
  - Offloaded icon copy/decode, eval media cleanup, and memoized `/proc/cpuinfo` reads off the main thread (#61).
  - Persisted form drafts, screen, and history offset in `onSaveInstanceState`, retained `EvaluationController` across configuration changes, tracked/dismissed active dialogs in `onDestroy()`, migrated API 33+ back handling to `OnBackInvokedDispatcher`, and guarded busy library card taps (#62).
  - Raised interactive controls to `>= 48dp` with `WRAP_CONTENT` and fixed WCAG AA contrast ratios across `TabularForm` hints, `AppTheme.VERMILION_TEXT`, and `StandaloneTheme.readableAccentTextOnLight()` (against both white and `softTint`) (#63, #64).
- **Python SDK & Compatibility Parity (`PY-6`, `PY-7`, `PY-8`):** Required `default` values on `required=False` native inputs in Python and Java, aligned version-specifier and hyphenated capability grammars across Python and Android, and added context-manager cleanup on `_AlignedZipWriter` (#49, #50, #51).
- **Landing Page Accuracy (`WEB-4`):** Updated `site/index.html` to showcase all 10 native ops, `audio`/`boxes`/`json`, `aether eval` & `diff`, standalone APK export, and a hero `Read Docs` CTA (#47).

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
