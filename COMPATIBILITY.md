# Android compatibility (`android-0.8`)

Use `aether check` before packaging a project. A supported project fits the declared capabilities of `android-0.8`. `needs_device_test` means a phone run is still needed to verify execution, prediction agreement, or resource use.

```powershell
aether capabilities
aether check examples/delivery_time.py --target android-0.8
aether check examples/delivery_time.py --json --device-api 35 --device-abi arm64-v8a
aether package examples/delivery_time.py -o .work/delivery.aether
```

`check` accepts a Python definition or a `.aether` bundle. For a definition, Aether loads the Python file on the laptop to obtain its declarations, inspects the `.onnx` or `.tflite` tensor signatures, verifies shapes/dtypes/operations/controls, and runs expected desktop examples (add `--static-only` to skip example execution). For a bundle, Aether verifies archive entries, hashes, and manifest metadata without executing Python code.

## Available runtimes

| Runtime ID | Version | Model and pipeline path |
| --- | --- | --- |
| `onnx` | `1.20.0` | Generic ONNX Runtime (`.onnx`), including `ai.onnx.ml` pipelines exported from scikit-learn (`skl2onnx` with `options={"zipmap": False}`), XGBoost/LightGBM (`onnxmltools`), and PyTorch (`torch.onnx.export`). Supports `float32`, `int32`, `int64`, `uint8`, `int8`, and `string` tensors. Supports `image`, `audio`, `integer`, `number`, `choice`, `toggle`, and `text` inputs, plus chained ONNX models. |
| `litert` | `1.4.2` | Generic Google LiteRT (`.tflite`) for TensorFlow, Keras, and `ai-edge-torch` models. Supports `float32`, `uint8`, `int8`, `int32`, and `int64` tensors. Supports `image`, `audio`, `integer`, `number`, `choice`, `toggle`, and `text` inputs, plus chained LiteRT models. |
| `executorch` | Unavailable | Reserved for a future runtime. The app reports a requirement for it as unsupported. |

The APK is ARM64 (`arm64-v8a`) targeting Android API 24 or newer. Android 0.8 runs **native ONNX Runtime and LiteRT with pure-Java preprocessing/postprocessing** — there is no embedded Python runtime in the APK.

## Registered operations

| Step | Capability ID | Purpose |
| --- | --- | --- |
| `ImagePreprocess` | `image-preprocess` | Decode JPEG/PNG (`preserve` or `exif` orientation, max 12 MP), convert `rgb`/`bgr`/`grayscale`, deterministic `bilinear`/`nearest` resize with `stretch`/`center_crop`/`letterbox` fit (`pad_value`, optional `meta_output`), `NHWC`/`NCHW` layout, `scale`, `mean`/`std` normalization, `float32`/`uint8`/`int8` cast. |
| `AudioPreprocess` | `audio-preprocess` | Decode 16-bit PCM WAV (`mono`/channel-averaged, linear resample), Hann window + radix-2 FFT magnitude, HTK log-mel spectrogram, or DCT-II `n_mfcc` features in `NTC`/`NHWC` layout. |
| `TabularFeatures` | `tabular-features` | Pack numeric/toggle fields into a 1D or 2D `float32`/`int32`/`int64` tensor. |
| `AffineValues` | `affine-values` | Linear `x * scale + offset` (converts toggles to `0`/`1`, or scales output units). |
| `MathTransform` | `math-transform` | Scalar `log`, `log1p`, `exp`, `expm1`, `sqrt`, `abs`, `sigmoid`, `tanh`, `pow`, and `clip` with domain checks. |
| `CombineValues` | `combine-values` | Binary scalar feature math: `add`, `sub`, `mul`, `div`, `min`, `max`. |
| `OneHotEncode` | `one-hot-encode` | Map a `choice` string into `0.0`/`1.0` outputs (full or drop-first). |
| `OrdinalEncode` | `ordinal-encode` | Map a `choice`/string category to an integer ID (`start`, optional `unknown_index`). |
| `Quantize` | `quantize` | Affine-quantize float tensors to `int8`/`uint8` (`scale`, `zero_point`). |
| `Dequantize` | `dequantize` | Affine-dequantize integer tensors to `float32` (`scale`, `zero_point`). |
| `TextTokenize` | `text-tokenize` | WordPiece (`##`), whitespace, or BPE (`merges`) tokenization into `[1, max_length]` `int64`/`int32` IDs + optional attention mask. |
| `TokenClassify` | `token-classify` | Align per-token NER/PII logits to basic text tokens for `Output(..., "tokens")`. |
| `Classify` | `classify` | Raw, `softmax`, or `sigmoid` (including 1-logit binary, `multi_label` thresholds, and `top_k`) classification into `label` and optional `scores`. |
| `DetectBoxes` | `detect-boxes` | Parse `xyxy`/`cxcywh` detection tensors (`[N, 6]` or `[N, 4+C]`) with optional `image_meta` un-letterbox and greedy per-class NMS for `Output(..., "boxes")`. |
| `SegmentMask` | `segment-mask` | Decode `argmax` or binary `sigmoid` segmentation logits into an RLE mask + class coverage map for `Output(..., "mask")` overlay. |
| `DetectKeypoints` | `detect-keypoints` | Decode `yx_score`, `xy_score`, or `heatmap_nchw`/`heatmap_nhwc` pose keypoints + skeleton edges for `Output(..., "keypoints")` overlay. |
| `CTCDecode` | `ctc-decode` | Greedy CTC argmax + repeat collapse + blank removal decoder for speech-to-text / sequence models. |
| `ExtractScalar` | `extract-scalar` | Extract a scalar value from a model output tensor by index. |
| `OnnxModel` | `onnx-inference` | Execute one or more `.onnx` models matching declared tensor specs. |
| `LiteRTModel` | `litert-inference` | Execute one or more `.tflite` models matching declared tensor specs. |

## Python execution boundaries

Custom Python functions (`Step`) and `SklearnModel` pickle/joblib objects run only on the desktop (`aether run`). Android rejects bundles containing `source/*.py` files, `Step` operations (`python.desktop_only`), or phone `requirements` (`dependency.adapter_unsupported`). Bake custom preprocessing/feature-engineering into your `.onnx`/`.tflite` graph or express it using the registered operations above.

## Read the report

- `supported`: item satisfies the `android-0.8` contract.
- `unsupported`: prevents packaging or phone activation; gives a nonzero CLI exit code.
- `needs_device_test`: requires an actual phone run to confirm runtime behavior and latency.

## Inspection and mobile limits

- Maximum archive download: 128 MiB; maximum expanded assets: 128 MiB; maximum manifest: 1 MiB.
- Manifest JSON: unique object keys, finite numbers only, nesting depth ≤ 20.
- Limits: up to 32 steps, 64 input/output fields, 1,024 class labels, 16 reference examples, numeric magnitude ≤ `1e12`, signed 32-bit integers, JPEG/PNG images ≤ 12 MP (32 MiB selected file).

Run the offline host and JVM parity tests:

```powershell
python -m unittest discover -s tests -v
```
