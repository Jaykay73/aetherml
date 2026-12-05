# Contributing to AetherML

Thank you for helping improve AetherML.

## Development Setup

Requirements:
- Python 3.11+
- JDK 17 (needed for cross-language JVM parity tests and Android builds)
- Android SDK 35 + Gradle 8.11.1 (for building the Android APK)

Install the package and dev/test dependencies in editable mode:

```bash
pip install -e ".[preview,onnx,sklearn]"
pip install torch tensorflow-cpu ruff build twine
```

## Running Checks

```bash
# Python linter
ruff check --select E,F,W --ignore E501 aether tests examples

# Python SDK + cross-language JVM parity suite
python -m unittest discover -s tests -v

# Android APK build + lint
gradle -p android assembleDebug lintDebug
```

### Android Emulator Builds (`x86_64`)

Release APKs ship `arm64-v8a` only by default. To build a local APK for an `x86_64` Android Emulator alongside `arm64-v8a`:

```bash
gradle -p android assembleDebug -PaetherAbis=arm64-v8a,x86_64
```

## Cross-Language Contract

Any change to [android_compatibility.json](aether/android_compatibility.json) or preprocessing/postprocessing ops in [native_ops.py](aether/native_ops.py) and [compatibility.py](aether/compatibility.py) must keep 100% parity with their pure-Java mirrors (`NativeOps.java`, `CompatibilityChecker.java`) and pass [test_java_parity.py](tests/test_java_parity.py).

## Submitting a Pull Request

1. Keep changes focused and add/update tests covering new behavior.
2. Verify `ruff`, `python -m unittest discover -s tests -v`, and `gradle -p android assembleDebug lintDebug` pass locally.
3. Update `CHANGELOG.md` and `site/docs.html` / `README.md` if CLI flags, ops, or mobile behavior changed.
4. Do not commit `.aether`, `.onnx`, `.tflite`, keystores, or build outputs.
