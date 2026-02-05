"""Flask app for Pollution Prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from flask import Flask, render_template, request


# -----------------------------
# Configuration
# -----------------------------
MODEL_PATH = Path("model/pollution_model.pkl")

# Simple AQI category mapping (can be adjusted as needed)
AQI_CATEGORIES = [
  (0, 50, "Good"),
  (51, 100, "Moderate"),
  (101, 200, "Poor"),
  (201, 10_000, "Severe"),
]

# Baseline "normal" pollutant levels for comparison charts (units same as dataset).
# You can tweak these values to match your local guidelines or dataset scale.
NORMAL_POLLUTANT_LEVELS = {
    "PM2.5": 12,
    "PM10": 50,
    "NO2": 40,
    "SO2": 20,
    "CO": 1.0,
    "O3": 50,
}


def load_model_artifact(path: Path) -> Dict:
    """Load the trained model artifact."""
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run model/train_model.py first."
        )
    return joblib.load(path)


def categorize_aqi(aqi_value: float) -> str:
    """Convert numeric AQI into a category label."""
    for low, high, label in AQI_CATEGORIES:
        if low <= aqi_value <= high:
            return label
    return "Unknown"


def make_display_names(columns: List[str]) -> Dict[str, str]:
    """Human-friendly labels for form fields."""
    mapping = {}
    for col in columns:
        cleaned = col.replace("_", " ").replace(".", " ")
        mapping[col] = cleaned.upper()
    return mapping


def get_normal_levels(feature_cols: List[str]) -> Dict[str, float]:
    """Return normal levels for available feature columns."""
    normals: Dict[str, float] = {}
    for col in feature_cols:
        normals[col] = NORMAL_POLLUTANT_LEVELS.get(col, 0.0)
    return normals


app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    artifact = load_model_artifact(MODEL_PATH)
    feature_cols = artifact["feature_columns"]
    display_names = make_display_names(feature_cols)
    return render_template("index.html", feature_cols=feature_cols, display_names=display_names)


@app.route("/predict", methods=["POST"])
def predict():
    artifact = load_model_artifact(MODEL_PATH)
    model = artifact["model"]
    feature_cols = artifact["feature_columns"]
    display_names = make_display_names(feature_cols)
    normal_levels = get_normal_levels(feature_cols)

    # Collect inputs from the form
    user_input = {}
    for col in feature_cols:
        val = request.form.get(col, "")
        try:
            user_input[col] = float(val)
        except ValueError:
            user_input[col] = None

    input_df = pd.DataFrame([user_input])

    # If any value is missing or invalid, show a friendly error
    if input_df.isna().any(axis=1).iloc[0]:
        return render_template(
            "result.html",
            error="Please enter valid numeric values for all fields.",
        )

    prediction = float(model.predict(input_df)[0])
    category = categorize_aqi(prediction)

    return render_template(
        "result.html",
        prediction=round(prediction, 2),
        category=category,
        feature_cols=feature_cols,
        display_names=display_names,
        input_values=user_input,
        normal_levels=normal_levels,
    )


if __name__ == "__main__":
    app.run(debug=True)
