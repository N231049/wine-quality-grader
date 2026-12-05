from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .decision_tree_model import build_decision_tree
from .random_forest_model import build_random_forest

FEATURES = [
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
    "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
    "pH", "sulphates", "alcohol",
]


def row_vector(row: dict[str, Any]) -> list[float]:
    values = [float(row[name]) for name in FEATURES]
    values.append(1.0 if row.get("color") == "White" else 0.0)
    return values


def make_pipeline(estimator: Any) -> Pipeline:
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), list(range(len(FEATURES)))),
        ("color", "passthrough", [len(FEATURES)]),
    ])
    return Pipeline([("features", preprocessing), ("regressor", estimator)])


def build_models() -> dict[str, Pipeline]:
    return {
        "random_forest": make_pipeline(build_random_forest()),
        "decision_tree": make_pipeline(build_decision_tree()),
    }


def train_and_save(
    records: list[dict[str, Any]], artifact_dir: Path,
) -> tuple[dict[str, Pipeline], dict[str, dict[str, float]]]:
    x = np.asarray([row_vector(row) for row in records], dtype=float)
    y = np.asarray([float(row["quality"]) for row in records], dtype=float)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=y,
    )
    models = build_models()
    metrics: dict[str, dict[str, float]] = {}
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        model.fit(x_train, y_train)
        estimate = model.predict(x_test)
        metrics[name] = {
            "mae": float(mean_absolute_error(y_test, estimate)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, estimate))),
            "r2": float(r2_score(y_test, estimate)),
        }
        joblib.dump(model, artifact_dir / (name + ".joblib"))
    (artifact_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8",
    )
    return models, metrics
