from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .evaluation import evaluate_predictions


@dataclass
class ModelResult:
    model_name: str
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    estimator: Any = None


def _build_feature_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical = ["ticker"]
    excluded = {"ticker", "date", "target_next_close"}
    numeric = [column for column in frame.columns if column not in excluded]
    return categorical, numeric


def _build_random_forest_model(
    numeric_features: list[str],
    categorical_features: list[str],
    random_state: int,
) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
        ]
    )
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=random_state,
        n_jobs=-1,
        min_samples_leaf=1,
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def _build_prediction_frame(frame: pd.DataFrame, predictions: pd.Series) -> pd.DataFrame:
    prediction_frame = frame[["ticker", "date", "target_next_close"]].copy().reset_index(drop=True)
    prediction_frame["prediction"] = predictions.reset_index(drop=True)
    return prediction_frame


def train_models(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    random_state: int = 42,
) -> list[ModelResult]:
    fit_frame = pd.concat([train_frame, validation_frame], ignore_index=True) if not validation_frame.empty else train_frame
    categorical_features, numeric_features = _build_feature_columns(fit_frame)
    feature_columns = categorical_features + numeric_features

    baseline_predictions = test_frame["close"].astype(float)
    baseline_frame = _build_prediction_frame(test_frame, baseline_predictions)
    baseline_metrics = evaluate_predictions(baseline_frame)

    advanced_model = _build_random_forest_model(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        random_state=random_state,
    )
    advanced_model.fit(fit_frame[feature_columns], fit_frame["target_next_close"])
    advanced_predictions = pd.Series(advanced_model.predict(test_frame[feature_columns]), index=test_frame.index)
    advanced_frame = _build_prediction_frame(test_frame, advanced_predictions)
    advanced_metrics = evaluate_predictions(advanced_frame)

    return [
        ModelResult(model_name="baseline", metrics=baseline_metrics, predictions=baseline_frame),
        ModelResult(
            model_name="random_forest",
            metrics=advanced_metrics,
            predictions=advanced_frame,
            estimator=advanced_model,
        ),
    ]
