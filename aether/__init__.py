"""Build and run an AetherML app spec."""

from .bundle import read_manifest
from .eval import evaluate_spec
from .models import LiteRTModel, OnnxModel, SklearnModel
from .native_ops import (
    AffineValues, AudioPreprocess, Classify, DetectBoxes, ExtractScalar, ImagePreprocess,
    MathTransform, OneHotEncode, TabularFeatures, TextTokenize,
)
from .pipeline import AppSpec, Asset, Example, Pipeline, Step
from .schema import Input, Output, PipelineError, SpecError

__all__ = [
    "AffineValues", "AppSpec", "Asset", "AudioPreprocess", "Classify", "DetectBoxes", "Example",
    "ExtractScalar", "ImagePreprocess", "Input", "LiteRTModel", "MathTransform", "OneHotEncode",
    "OnnxModel", "Output", "Pipeline", "PipelineError", "SklearnModel", "SpecError", "Step",
    "TabularFeatures", "TextTokenize", "evaluate_spec", "read_manifest",
]
