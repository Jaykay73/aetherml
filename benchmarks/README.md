# Android Device Benchmarks

AetherML benchmarks real-world models using **frozen `.aether` bundles** so every Android phone runs the exact same model weights, graph, inputs, and native ops — with **zero PyTorch, TensorFlow, scikit-learn, or ADB setup** required on your laptop.

Every exported Android JSON includes `project.content_sha256` alongside device telemetry (`soc_manufacturer`, `soc_model`, `cpu_cores`, `ram_total_mb`, `android_version`, `model`, `app_version`), runtime settings, cold latency, warm `p50`/`p95` latencies, and RSS memory deltas (raw user inputs are excluded by default).

## Frozen Benchmark Bundles

| Model                                                            | Bundle                                                     | Task                                            | Runtime       | Size               | SHA-256                                                            |
| ---------------------------------------------------------------- | ---------------------------------------------------------- | ----------------------------------------------- | ------------- | ------------------ | ------------------------------------------------------------------ |
| Washington House Price Predictor (`washington-house-price-onnx`) | [`bundles/house_price.aether`](bundles/house_price.aether) | Tabular regression + bundled 908-row `test.csv` | `onnx 1.20.0` | 60.2 KB (61,639 B) | `4341641986b234654ff0c8d168d7e29b341252a40ba689473687e81a210a6085` |

> More real-world frozen bundles (e.g. Breast Cancer classification) will be added to `bundles/` in the same format as they are ready.

---

## How to Benchmark Your Android Phone (5 minutes)

1. **Install the Android companion app** (`AetherML.apk`, `v0.8.8` or later) from [GitHub Releases](https://github.com/Jaykay73/aetherml/releases/latest) on an ARM64 Android 7.0+ (API 24+) phone.
2. **Serve the frozen bundle from your laptop** (Python 3.11+):
   ```bash
   pip install aether-mobile
   aether serve benchmarks/bundles/house_price.aether
   ```
   > **Don't want to clone the repo just to test?** Download [`house_price.aether`](https://github.com/Jaykay73/aetherml/raw/main/benchmarks/bundles/house_price.aether) directly and run `aether serve house_price.aether`.
3. **Import on your phone:** Open AetherML, tap **Scan project QR**, and scan the QR code printed in your terminal. The phone verifies the TLS pin, bundle SHA-256, and all 3 reference examples automatically.
4. **Keep test conditions consistent:** Plug in your phone (or stay above 30% battery with battery saver off). Tap **Runtime** on Home and select **CPU · 1 thread** _(you can optionally repeat with **CPU · 4 threads** as a second JSON)_.
5. **Run the benchmark & export:** Tap **Benchmark (20×)**, then tap **Export result as JSON**.
6. _(Optional)_ Tap **Evaluate test set** to run the bundled 908-row hold-out CSV on-device and tap **Export result as JSON**.
7. **Submit your result via Pull Request:**
   - Fork this repository.
   - Save your exported JSON under `benchmarks/results/house_price/<device-slug>-cpu-1t.json` (for example `google-pixel-8-cpu-1t.json`).
   - Add a row to the results table below.
   - Open a Pull Request — CI automatically validates your JSON schema, project ID, runtime ID, and device metadata via `tests/test_benchmarks.py`.

---

## Results — Washington House Price (`house_price.aether`)

_Manifest `content_sha256`: `2f453afb86e0e1e1045be2f39f78e3c22bd7245192c3f7eb9907f5063c7579d6`_

| Device         | SoC / Cores / RAM                    | Android     | Runtime & Threads                     | Cold (ms) | Warm p50 (ms) | Warm p95 (ms) | Peak RSS | Raw JSON                                               |
| -------------- | ------------------------------------ | ----------- | ------------------------------------- | --------: | ------------: | ------------: | -------: | ------------------------------------------------------ |
| Google Pixel 9 | Google Tensor G4 / 8 cores / 11.2 GB | 17 (API 37) | ONNX Runtime 1.20.0 / CPU / 1 thread  |   138.650 |         0.338 |         0.574 |   183 MB | [JSON](results/house_price/google-pixel-9-cpu-1t.json) |
| Google Pixel 9 | Google Tensor G4 / 8 cores / 11.2 GB | 17 (API 37) | ONNX Runtime 1.20.0 / CPU / 4 threads |    23.241 |         0.217 |         0.321 |   205 MB | [JSON](results/house_price/google-pixel-9-cpu-4t.json) |
| TECNO KM4k     | MediaTek MT6769 (Helio) / 8 cores / 3.7 GB | 15 (API 35) | ONNX Runtime 1.20.0 / CPU / 1 thread  |    94.170 |         0.760 |         1.979 |   160 MB | [JSON](results/house_price/tecno-km4k-cpu-1t.json) |
| TECNO KM4k     | MediaTek MT6769 (Helio) / 8 cores / 3.7 GB | 15 (API 35) | ONNX Runtime 1.20.0 / CPU / 4 threads |    47.660 |         0.357 |         0.706 |   160 MB | [JSON](results/house_price/tecno-km4k-cpu-4t.json) |
