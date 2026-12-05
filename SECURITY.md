# Security & Performance Architecture

AetherML separates authoring (Python on your laptop) from execution (native Android runtimes on your phone) so downloaded project bundles contain only declarative JSON metadata, binary model graphs (`.onnx` / `.tflite`), and sample assets — never executable code.

| Area | Design & Safeguard |
| --- | --- |
| Bundle & JSON validation | Archives, `manifest.json`, and expanded entry sizes are strictly bounded. Both Python and pure-Java (`StrictJson`) parsers reject duplicate keys, nesting depth > 20, and non-finite numbers (`NaN` / `Infinity`). Packaging checks `TFL3` headers for LiteRT and protobuf structures for ONNX (rejecting Python-only `ZipMap` outputs). |
| Local QR transport | `aether serve` and `aether preview` serve bundles over ephemeral HTTPS pinned by certificate SHA-256 and bundle SHA-256 inside the QR payload. Connection counts and socket timeouts are bounded, and `open.html` keeps pairing URIs inside `#fragment` client-side so local IPs/pins never reach external servers. |
| Native Android runtime | No embedded Python interpreter or pickle/joblib deserialization on Android. Inference runs natively in ONNX Runtime (`1.20.0`) and LiteRT (`1.4.2`) with deterministic Java `NativeOps` (`float32` bilinear/nearest resize, affine transforms, math, one-hot encoding, softmax/argmax) and `ExifInterface` image decoding. |
| Memory & scanner limits | Image decoding enforces JPEG/PNG up to 12 MP and 32 MiB file size, recycles temporary `Bitmap` instances promptly, and reuses LiteRT direct `ByteBuffer`s and camera preview buffers. |
| Atomic installation & privacy | Downloads are verified in staging (TLS pin, SHA-256, `CompatibilityChecker`, and reference example parity) before swapping the active project. Raw test inputs are excluded from SQLite run history and JSON exports, and `allowBackup="false"` + `data_extraction_rules.xml` disable cloud backup and device transfer. |
| Verified offline performance | `android/build/outputs/apk/debug/AetherML-debug.apk` is 23.6 MB (`23,602,839` bytes). Verified offline on TECNO KM4k (Android 15, `arm64-v8a`): `delivery` (`onnx`) 94.2 ms cold / 2.5 ms warm median; `customer_tier` (`onnx`) 108.0 ms cold / 3.9 ms warm median; `shapes_onnx` (`onnx`) 103.3 ms cold / 10.5 ms warm median; `shapes_litert` (`litert`) 72.1 ms cold / 7.6 ms warm median. |
