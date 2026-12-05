"""Train and export sample ONNX and LiteRT (.tflite) models for Aether 0.8."""

from pathlib import Path

import numpy as np
from PIL import Image
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, Int64TensorType, StringTensorType
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
import tensorflow as tf
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / ".work" / "models"
SHAPE_LABELS = ("red_square", "green_circle", "blue_stripes")
TIER_LABELS = ("Standard", "Plus", "VIP")


def _draw_shape(cls_idx, rng, size=32):
    img = np.full((size, size, 3), 24, dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    dx = int(rng.integers(-2, 3))
    dy = int(rng.integers(-2, 3))
    if cls_idx == 0:  # red_square
        mask = (np.abs(xx - (size // 2 + dx)) <= 8) & (np.abs(yy - (size // 2 + dy)) <= 8)
        img[mask] = [230, 40, 40]
    elif cls_idx == 1:  # green_circle
        dist2 = (xx - (size // 2 + dx)) ** 2 + (yy - (size // 2 + dy)) ** 2
        mask = dist2 <= 9 ** 2
        img[mask] = [40, 220, 60]
    else:  # blue_stripes
        mask = ((xx + yy + dx) % 6) < 3
        img[mask] = [45, 95, 235]
    noise = rng.integers(-10, 11, size=img.shape)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _train_delivery_tree(out_dir):
    training = np.array(
        [(0.5, 1, 0), (2, 1, 0), (2, 1, 1), (3, 2, 1), (7, 3, 0), (9, 4, 1)],
        dtype=np.float32,
    )
    targets = np.array([420, 600, 840, 1140, 1500, 2100], dtype=np.float32)
    tree = DecisionTreeRegressor(max_depth=3, random_state=1).fit(training, targets)
    proto = convert_sklearn(tree, initial_types=[("features", FloatTensorType([None, 3]))], target_opset=17)
    (out_dir / "delivery_tree.onnx").write_bytes(proto.SerializeToString())


def _train_customer_tier_rf(out_dir):
    rng = np.random.default_rng(7)
    countries = ["France", "Germany", "Spain"]
    plans = ["Basic", "Pro"]
    rows = []
    labels = []
    for _ in range(120):
        country = countries[int(rng.integers(0, len(countries)))]
        plan = plans[int(rng.integers(0, len(plans)))]
        age = int(rng.integers(18, 75))
        spend = float(np.round(rng.uniform(10.0, 500.0), 2))
        score = spend + (120.0 if plan == "Pro" else 0.0) + (40.0 if country == "Germany" else 0.0) + age * 0.8
        tier = 2 if score >= 420 else (1 if score >= 240 else 0)
        rows.append([country, plan, age, spend])
        labels.append(tier)

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(sparse_output=False), [0, 1]),
        ("num", StandardScaler(), [2, 3]),
    ])
    clf = SkPipeline([
        ("pre", pre),
        ("rf", RandomForestClassifier(n_estimators=15, max_depth=4, random_state=42)),
    ]).fit(rows, labels)
    initial_types = [
        ("country", StringTensorType([None, 1])),
        ("plan", StringTensorType([None, 1])),
        ("age", Int64TensorType([None, 1])),
        ("monthly_spend", FloatTensorType([None, 1])),
    ]
    proto = convert_sklearn(clf, initial_types=initial_types, target_opset=17, options={"zipmap": False})
    (out_dir / "customer_tier_rf.onnx").write_bytes(proto.SerializeToString())


class ShapesTorchCnn(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 3),
        )

    def forward(self, x):
        return self.net(x)


def _train_shape_models(out_dir):
    rng = np.random.default_rng(42)
    xs = []
    ys = []
    for cls_idx in range(3):
        for _ in range(24):
            xs.append(_draw_shape(cls_idx, rng))
            ys.append(cls_idx)
    x_nhwc = np.stack(xs, axis=0).astype(np.float32) / 255.0
    y_arr = np.array(ys, dtype=np.int64)

    # Save 3 clean sample PNGs for examples.
    sample_rng = np.random.default_rng(100)
    for cls_idx, name in enumerate(SHAPE_LABELS):
        Image.fromarray(_draw_shape(cls_idx, sample_rng)).save(out_dir / f"{name}.png")

    # 1. PyTorch CNN -> shapes_cnn.onnx (expects NCHW normalized (x/255 - 0.5)/0.5).
    torch.manual_seed(0)
    model_pt = ShapesTorchCnn()
    opt = torch.optim.Adam(model_pt.parameters(), lr=0.02)
    loss_fn = nn.CrossEntropyLoss()
    x_nchw = torch.from_numpy(np.transpose((x_nhwc - 0.5) / 0.5, (0, 3, 1, 2)))
    y_torch = torch.from_numpy(y_arr)
    model_pt.train()
    for _ in range(35):
        opt.zero_grad()
        loss = loss_fn(model_pt(x_nchw), y_torch)
        loss.backward()
        opt.step()
    model_pt.eval()
    dummy = torch.zeros(1, 3, 32, 32, dtype=torch.float32)
    torch.onnx.export(
        model_pt, dummy, str(out_dir / "shapes_cnn.onnx"),
        input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False,
    )

    # 2. Keras CNN -> shapes_cnn.tflite (expects NHWC 0..1 float32).
    tf.random.set_seed(0)
    inp = tf.keras.Input(shape=(32, 32, 3), batch_size=1, dtype=tf.float32, name="image")
    h = tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu")(inp)
    h = tf.keras.layers.MaxPooling2D(2)(h)
    h = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(h)
    h = tf.keras.layers.GlobalAveragePooling2D()(h)
    out = tf.keras.layers.Dense(3, activation="softmax")(h)
    keras_model = tf.keras.Model(inputs=inp, outputs=out)
    keras_model.compile(optimizer=tf.keras.optimizers.Adam(0.02), loss="sparse_categorical_crossentropy")
    keras_model.fit(x_nhwc, y_arr, epochs=25, batch_size=12, verbose=0)
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    (out_dir / "shapes_cnn.tflite").write_bytes(converter.convert())


def ensure_models(out_dir=MODELS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    needed = (
        "delivery_tree.onnx", "customer_tier_rf.onnx",
        "shapes_cnn.onnx", "shapes_cnn.tflite",
        "red_square.png", "green_circle.png", "blue_stripes.png",
    )
    if all((out_dir / name).is_file() for name in needed):
        return out_dir
    _train_delivery_tree(out_dir)
    _train_customer_tier_rf(out_dir)
    _train_shape_models(out_dir)
    return out_dir


if __name__ == "__main__":
    dest = ensure_models()
    print(f"Trained and exported sample models to {dest}")
