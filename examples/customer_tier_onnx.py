"""Customer tier Random Forest with ColumnTransformer baked into ONNX."""

from aether import Classify, Example, Input, OnnxModel, Output, Pipeline
from examples.train_models import MODELS_DIR, TIER_LABELS, ensure_models


ensure_models(MODELS_DIR)

_model_step = OnnxModel(
    "customer_tier_rf.onnx",
    inputs={
        "country": "country",
        "plan": "plan",
        "age": "age",
        "monthly_spend": "monthly_spend",
    },
    outputs={"probabilities": "probs"},
    label="Run ONNX Random Forest",
)


def _expected(country, plan, age, monthly_spend):
    probs = _model_step.execute(
        {"in_0": country, "in_1": plan, "in_2": age, "in_3": monthly_spend},
        MODELS_DIR / "customer_tier_rf.onnx",
    )[0].tolist()
    best = max(range(len(probs)), key=probs.__getitem__)
    return {"prediction": TIER_LABELS[best], "scores": [float(p) for p in probs]}


pipeline = Pipeline(
    _model_step,
    Classify("probs", TIER_LABELS, scores_output="scores", softmax=False, label="Format tier prediction"),
    name="Customer tier classifier",
    project_id="customer-tier-onnx",
    version="1",
    root=MODELS_DIR,
    inputs=[
        Input("country", choices=("France", "Germany", "Spain"), default="France", label="Country"),
        Input("plan", choices=("Basic", "Pro"), default="Basic", label="Plan"),
        Input("age", int, default=35, minimum=18, maximum=100, label="Age"),
        Input("monthly_spend", float, default=180.0, minimum=0.0, maximum=10000.0, unit="USD", label="Monthly spend"),
    ],
    outputs=[
        Output.label("prediction", "Customer tier"),
        Output("scores", "scores", "Class probabilities"),
    ],
    examples=[
        Example("Basic low spend", {"country": "France", "plan": "Basic", "age": 25, "monthly_spend": 60.0},
                _expected("France", "Basic", 25, 60.0)),
        Example("Pro high spend", {"country": "Germany", "plan": "Pro", "age": 48, "monthly_spend": 420.0},
                _expected("Germany", "Pro", 48, 420.0)),
    ],
)
