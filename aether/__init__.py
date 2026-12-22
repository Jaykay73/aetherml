"""Build and run an AetherML app spec."""

from importlib.metadata import PackageNotFoundError, version as _package_version

try:
    __version__ = _package_version("aether-mobile")
except PackageNotFoundError:
    __version__ = "0.8.8"

from .apk_export import export_standalone_apk
from .bundle import read_manifest
from .diff import compare_reports
from .eval import evaluate_spec
from .models import LiteRTModel, OnnxModel, SklearnModel
from .native_ops import (
    AffineValues, AudioPreprocess, CTCDecode, Classify, CombineValues, Dequantize,
    DetectBoxes, DetectKeypoints, ExtractScalar, ImagePreprocess, MathTransform,
    OneHotEncode, OrdinalEncode, Quantize, SegmentMask, TabularFeatures, TextTokenize,
    TokenClassify,
)
from .pipeline import AppSpec, Asset, Example, Pipeline, Step
from .schema import Input, Output, PipelineError, SpecError

__all__ = [
    "AffineValues", "AppSpec", "Asset", "AudioPreprocess", "CTCDecode", "Classify",
    "CombineValues", "Dequantize", "DetectBoxes", "DetectKeypoints", "Example",
    "ExtractScalar", "ImagePreprocess", "Input", "LiteRTModel", "MathTransform",
    "OneHotEncode", "OnnxModel", "OrdinalEncode", "Output", "Pipeline", "PipelineError",
    "Quantize", "SegmentMask", "SklearnModel", "SpecError", "Step", "TabularFeatures",
    "TextTokenize", "TokenClassify", "__version__", "compare_reports", "evaluate_spec",
    "export_standalone_apk", "read_manifest",
]
