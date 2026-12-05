"""Predict delivery time with an ONNX decision tree and native pre/postprocessing steps."""

from aether import (
    AffineValues, Example, ExtractScalar, Input, OnnxModel, Output, Pipeline, TabularFeatures,
)
from examples.train_models import MODELS_DIR, ensure_models


ensure_models(MODELS_DIR)

_model_step = OnnxModel("delivery_tree.onnx", "features", "raw_seconds", label="Run ONNX decision tree")


def expected(distance_m, stops, rush_hour):
    raw = _model_step.execute(
        {"in_0": [[distance_m / 1000.0, float(stops), 1.0 if rush_hour else 0.0]]},
        MODELS_DIR / "delivery_tree.onnx",
    )
    seconds = float(raw.reshape(-1)[0])
    return {"estimated_minutes": seconds / 60.0, "estimated_seconds": seconds}


pipeline = Pipeline(
    AffineValues(
        "prepare_delivery_features",
        {"distance_km": ("distance_m", 0.001, 0.0), "rush_flag": ("rush_hour", 1.0, 0.0)},
        label="Normalize delivery inputs",
    ),
    TabularFeatures(("distance_km", "stops", "rush_flag"), label="Assemble tree features"),
    _model_step,
    ExtractScalar("raw_seconds", "estimated_seconds", label="Read predicted seconds"),
    AffineValues(
        "format_delivery_time",
        {"estimated_minutes": ("estimated_seconds", 1.0 / 60.0, 0.0)},
        label="Convert seconds to minutes",
    ),
    name="Delivery time estimator",
    project_id="delivery-time-onnx",
    version="1",
    root=MODELS_DIR,
    inputs=[
        Input(
            "distance_m", float, label="Route distance", unit="m",
            minimum=0, maximum=30000, default=2000.0,
            description="Enter the full route distance.",
        ),
        Input("stops", int, label="Stops", minimum=1, maximum=20, default=1),
        Input("rush_hour", bool, label="Rush hour", default=False),
    ],
    outputs=[
        Output("estimated_minutes", "score", "Estimated travel time", unit="min"),
        Output("estimated_seconds", "score", "Estimated travel time", unit="s"),
    ],
    examples=[
        Example("Short route", {"distance_m": 1800.0, "stops": 1, "rush_hour": False}, expected(1800.0, 1, False)),
        Example("Busy route", {"distance_m": 2250.0, "stops": 1, "rush_hour": True}, expected(2250.0, 1, True)),
    ],
)
