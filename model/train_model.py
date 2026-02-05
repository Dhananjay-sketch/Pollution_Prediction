"""
Train and evaluate pollution prediction models.

This script:
1) Loads and cleans the CSV dataset
2) Preprocesses features (missing values, selection)
3) Trains Linear Regression and Random Forest models
4) Evaluates models and selects the best one
5) Saves the trained model artifact with joblib
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor


# -----------------------------
# Configuration (edit if needed)
# -----------------------------
DATA_PATH = Path("data/pollution_data.csv")
MODEL_PATH = Path("model/pollution_model.pkl")
RANDOM_SEED = 42
TEST_SIZE = 0.2

# Common target column name. We try this first, then fall back to variants.
TARGET_CANDIDATES = ["aqi", "AQI", "air_quality_index", "AirQualityIndex"]


@dataclass
class ModelResult:
    name: str
    model: Pipeline
    r2: float
    mae: float


# -----------------------------
# Step 1: Load dataset
# -----------------------------
def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the dataset from CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Place your CSV there and try again."
        )

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Loaded dataset is empty. Please check the CSV file.")

    return df


# -----------------------------
# Step 2: Preprocess dataset
# -----------------------------
def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names for easier matching."""
    df = df.copy()
    df.columns = [col.strip() for col in df.columns]
    return df


def find_target_column(df: pd.DataFrame) -> str:
    """Find a target column (AQI) from known candidates."""
    for col in TARGET_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(
        "Could not find an AQI target column. "
        "Expected one of: " + ", ".join(TARGET_CANDIDATES)
    )


def select_feature_columns(df: pd.DataFrame, target_col: str) -> List[str]:
    """Select numeric feature columns (excluding target)."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c != target_col]

    if not feature_cols:
        raise ValueError(
            "No numeric feature columns found. "
            "Please ensure pollutant columns are numeric (PM2.5, PM10, NO2, SO2, CO, etc.)."
        )

    return feature_cols


# -----------------------------
# Step 3: Train and evaluate
# -----------------------------
def build_preprocessor(feature_cols: List[str]) -> ColumnTransformer:
    """Create a simple preprocessing pipeline for numeric features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, feature_cols),
        ],
        remainder="drop",
    )


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: ColumnTransformer,
) -> List[ModelResult]:
    """Train Linear Regression and Random Forest models."""
    models = []

    # Model 1: Linear Regression
    lin_reg = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", LinearRegression()),
        ]
    )
    lin_reg.fit(X_train, y_train)
    models.append(("Linear Regression", lin_reg))

    # Model 2: Random Forest Regressor
    rf_reg = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_reg.fit(X_train, y_train)
    models.append(("Random Forest", rf_reg))

    results: List[ModelResult] = []
    for name, model in models:
        results.append(ModelResult(name=name, model=model, r2=0.0, mae=0.0))

    return results


def evaluate_models(
    results: List[ModelResult],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> List[ModelResult]:
    """Evaluate each model using R2 and MAE."""
    evaluated: List[ModelResult] = []

    for result in results:
        preds = result.model.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        evaluated.append(
            ModelResult(name=result.name, model=result.model, r2=r2, mae=mae)
        )

    return evaluated


def select_best_model(results: List[ModelResult]) -> ModelResult:
    """Pick the best model by R2 score (higher is better), then MAE."""
    results_sorted = sorted(
        results, key=lambda r: (r.r2, -r.mae), reverse=True
    )
    return results_sorted[0]


# -----------------------------
# Step 4: Save best model
# -----------------------------
def save_artifact(
    model: Pipeline,
    feature_cols: List[str],
    target_col: str,
    metrics: Dict[str, Dict[str, float]],
    path: Path,
) -> None:
    """Save model and metadata with joblib."""
    artifact = {
        "model": model,
        "feature_columns": feature_cols,
        "target_column": target_col,
        "metrics": metrics,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


# -----------------------------
# Main pipeline
# -----------------------------
def main() -> None:
    # 1) Load
    df = load_dataset(DATA_PATH)

    # 2) Preprocess
    df = normalize_column_names(df)
    target_col = find_target_column(df)
    df = df.dropna(subset=[target_col])  # remove rows without target
    feature_cols = select_feature_columns(df, target_col)

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    preprocessor = build_preprocessor(feature_cols)

    # 3) Train and evaluate
    candidates = train_models(X_train, y_train, preprocessor)
    evaluated = evaluate_models(candidates, X_test, y_test)

    metrics: Dict[str, Dict[str, float]] = {}
    for res in evaluated:
        metrics[res.name] = {"r2": res.r2, "mae": res.mae}
        print(f"{res.name} -> R2: {res.r2:.4f}, MAE: {res.mae:.4f}")

    best = select_best_model(evaluated)
    print(f"Best Model: {best.name}")

    # 4) Save
    save_artifact(best.model, feature_cols, target_col, metrics, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
