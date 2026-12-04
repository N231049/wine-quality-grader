from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import joblib
import requests
from flask import Flask, jsonify, request, send_from_directory

from models.model_factory import FEATURES, row_vector, train_and_save

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
DATA_DIR = Path(__file__).resolve().parent / "data"
ARTIFACT_DIR = Path(__file__).resolve().parent / "model_artifacts"
UCI_FILES = {
    "Red": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
    "White": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv",
}

app = Flask(__name__)
DATA: list[dict[str, Any]] | None = None
MODELS: dict[str, Any] = {}
MODEL_METRICS: dict[str, dict[str, float]] = {}


def normalize_name(name: str) -> str:
    normalized = name.strip().strip('"').lower().replace(" ", "_")
    return "pH" if normalized == "ph" else normalized


def read_uci_file(color: str, path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        response = requests.get(UCI_FILES[color], timeout=45)
        response.raise_for_status()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter=";")
        if not reader.fieldnames:
            raise RuntimeError("The UCI CSV file has no column header.")
        columns = {normalize_name(name): name for name in reader.fieldnames}
        needed = FEATURES + ["quality"]
        missing = [name for name in needed if name not in columns]
        if missing:
            raise RuntimeError("Dataset is missing columns: " + ", ".join(missing))
        for raw in reader:
            try:
                record = {name: float(raw[columns[name]]) for name in needed}
            except (TypeError, ValueError):
                continue
            record["color"] = color
            rows.append(record)
    return rows


def load_dataset() -> list[dict[str, Any]]:
    rows = read_uci_file("Red", DATA_DIR / "winequality-red.csv")
    rows.extend(read_uci_file("White", DATA_DIR / "winequality-white.csv"))
    for index, row in enumerate(rows, start=1):
        row["id"] = index
    if not rows:
        raise RuntimeError("No wine rows were found in the UCI CSV files.")
    return rows


def ensure_ready() -> None:
    global DATA, MODELS, MODEL_METRICS
    if DATA is None:
        DATA = load_dataset()
        names = ("random_forest", "decision_tree")
        metrics_path = ARTIFACT_DIR / "metrics.json"
        model_paths = {name: ARTIFACT_DIR / (name + ".joblib") for name in names}
        if metrics_path.exists() and all(path.exists() for path in model_paths.values()):
            try:
                MODELS = {name: joblib.load(path) for name, path in model_paths.items()}
                MODEL_METRICS = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                MODELS, MODEL_METRICS = train_and_save(DATA, ARTIFACT_DIR)
        else:
            MODELS, MODEL_METRICS = train_and_save(DATA, ARTIFACT_DIR)


def grade_name(value: float) -> str:
    if value >= 7:
        return "High"
    if value >= 6:
        return "Good"
    if value >= 5:
        return "Typical"
    return "Low"


@app.get("/")
def home():
    return send_from_directory(FRONTEND, "index.html")


@app.get("/<path:filename>")
def frontend_file(filename: str):
    return send_from_directory(FRONTEND, filename)


@app.get("/api/health")
def health():
    try:
        ensure_ready()
        return jsonify({"status": "ok", "rows": len(DATA or []), "models": list(MODELS)})
    except Exception as exc:
        return jsonify({"status": "error", "error": str(exc)}), 503


@app.get("/api/data")
def get_data():
    try:
        ensure_ready()
    except Exception as exc:
        return jsonify({"error": str(exc)}), 503
    assert DATA is not None
    vectors = np.asarray([row_vector(row) for row in DATA], dtype=float)
    estimates = {
        name: model.predict(vectors)
        for name, model in MODELS.items()
    }
    records = []
    for index, row in enumerate(DATA):
        item = dict(row)
        for name, prediction in estimates.items():
            item["estimate_" + name] = float(prediction[index])
        records.append(item)
    return jsonify({
        "metrics": {
            "total": len(DATA),
            "red_count": sum(row["color"] == "Red" for row in DATA),
            "white_count": sum(row["color"] == "White" for row in DATA),
            "mean_quality": float(np.mean([row["quality"] for row in DATA])),
            "models": MODEL_METRICS,
            "default_model": "random_forest",
        },
        "records": records,
        "features": FEATURES,
    })


@app.post("/api/predict")
def predict():
    try:
        ensure_ready()
        body = request.get_json(force=True)
        color = body.get("color")
        model_name = body.get("model", "random_forest")
        if color not in ("Red", "White"):
            return jsonify({"error": "color must be Red or White"}), 400
        if model_name not in MODELS:
            return jsonify({"error": "Choose random_forest or decision_tree"}), 400
        raw = body.get("features", {})
        row = {name: float(raw[name]) for name in FEATURES}
        if not all(np.isfinite(value) for value in row.values()):
            return jsonify({"error": "All chemistry values must be finite numbers."}), 400
        row["color"] = color
        model = MODELS[model_name]
        estimate = float(model.predict(np.asarray([row_vector(row)], dtype=float))[0])
        estimate = max(0.0, min(10.0, estimate))
        estimator = model.named_steps["regressor"]
        importances = estimator.feature_importances_
        contributions = []
        for index, importance in enumerate(importances):
            if index < len(FEATURES):
                label = FEATURES[index].replace("_", " ").title()
            else:
                label = "Wine color: White"
            contributions.append({"feature": label, "importance": float(importance)})
        contributions.sort(key=lambda item: item["importance"], reverse=True)
        return jsonify({
            "model": model_name,
            "predicted_quality": estimate,
            "grade": grade_name(estimate),
            "mae": MODEL_METRICS[model_name]["mae"],
            "contributions": contributions[:5],
        })
    except KeyError as exc:
        return jsonify({"error": "Missing chemistry field: " + str(exc)}), 400
    except (TypeError, ValueError) as exc:
        return jsonify({"error": "Invalid chemistry values: " + str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
