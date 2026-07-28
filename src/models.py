"""
Baseline modelling utilities for the Customer Lifetime Value regression project.

This module is responsible for:

- defining baseline regression models;
- combining preprocessing and modelling steps;
- training regression pipelines;
- generating training and validation predictions;
- calculating regression evaluation metrics;
- comparing model performance consistently.

Feature engineering is handled in src.feature_engineering.
Feature preparation and preprocessing are handled in src.preprocessing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline

from xgboost import XGBRegressor


# ============================================================
# Project configuration
# ============================================================

RANDOM_STATE = 42


# ============================================================
# Baseline model definitions
# ============================================================

def get_baseline_models(
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Create the baseline regression estimators.

    Parameters
    ----------
    random_state : int, default=42
        Seed used by models with stochastic behaviour.

    Returns
    -------
    dict[str, Any]
        Dictionary containing model names and unfitted
        regression estimators.
    """
    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        ),

        "XGBoost": XGBRegressor(
            n_estimators=100,
            learning_rate=0.10,
            max_depth=3,
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    return models


# ============================================================
# Model pipeline construction
# ============================================================

def build_model_pipeline(
    preprocessor: ColumnTransformer,
    model: Any,
) -> Pipeline:
    """
    Combine an unfitted preprocessor and regression model.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        Unfitted preprocessing transformer.

    model : Any
        Unfitted regression estimator implementing fit
        and predict methods.

    Returns
    -------
    Pipeline
        Unfitted preprocessing and modelling pipeline.

    Raises
    ------
    TypeError
        If the preprocessor or model is invalid.
    """
    if not isinstance(
        preprocessor,
        ColumnTransformer,
    ):
        raise TypeError(
            "preprocessor must be a ColumnTransformer."
        )

    if not hasattr(model, "fit"):
        raise TypeError(
            "model must implement a fit method."
        )

    if not hasattr(model, "predict"):
        raise TypeError(
            "model must implement a predict method."
        )

    return Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                model,
            ),
        ]
    )


# ============================================================
# Regression metric calculation
# ============================================================

def calculate_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> dict[str, float]:
    """
    Calculate regression evaluation metrics.

    Parameters
    ----------
    y_true : pd.Series or np.ndarray
        Actual target values.

    y_pred : pd.Series or np.ndarray
        Predicted target values.

    Returns
    -------
    dict[str, float]
        Dictionary containing RMSE, MAE and R-squared.

    Raises
    ------
    ValueError
        If the actual and predicted arrays have different
        shapes or contain missing or infinite values.
    """
    y_true_array = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred_array = np.asarray(
        y_pred,
        dtype=float,
    )

    if y_true_array.shape != y_pred_array.shape:
        raise ValueError(
            "y_true and y_pred must have identical shapes."
        )

    if not np.isfinite(y_true_array).all():
        raise ValueError(
            "y_true contains missing or infinite values."
        )

    if not np.isfinite(y_pred_array).all():
        raise ValueError(
            "y_pred contains missing or infinite values."
        )

    rmse = np.sqrt(
        mean_squared_error(
            y_true_array,
            y_pred_array,
        )
    )

    mae = mean_absolute_error(
        y_true_array,
        y_pred_array,
    )

    r_squared = r2_score(
        y_true_array,
        y_pred_array,
    )

    return {
        "RMSE": float(rmse),
        "MAE": float(mae),
        "R²": float(r_squared),
    }


# ============================================================
# Target transformation helpers
# ============================================================

def transform_target_log(
    y: pd.Series,
) -> pd.Series:
    """
    Apply a log1p transformation to a non-negative target.

    Parameters
    ----------
    y : pd.Series
        Original target values.

    Returns
    -------
    pd.Series
        Log-transformed target values.

    Raises
    ------
    TypeError
        If y is not a pandas Series.

    ValueError
        If y contains missing, infinite or negative values.
    """
    if not isinstance(y, pd.Series):
        raise TypeError(
            "y must be a pandas Series."
        )

    y_array = y.to_numpy(
        dtype=float
    )

    if not np.isfinite(y_array).all():
        raise ValueError(
            "y contains missing or infinite values."
        )

    if (y_array < 0).any():
        raise ValueError(
            "y must be non-negative before applying log1p."
        )

    return np.log1p(y)


def inverse_transform_log_predictions(
    predictions: pd.Series | np.ndarray,
    clip_negative: bool = True,
) -> np.ndarray:
    """
    Convert log-scale predictions back to original target units.

    Parameters
    ----------
    predictions : pd.Series or np.ndarray
        Model predictions produced on the log scale.

    clip_negative : bool, default=True
        Whether to replace negative inverse-transformed
        predictions with zero.

    Returns
    -------
    np.ndarray
        Predictions expressed in the original target scale.
    """
    prediction_array = np.asarray(
        predictions,
        dtype=float,
    )

    if not np.isfinite(prediction_array).all():
        raise ValueError(
            "predictions contain missing or infinite values."
        )

    original_scale_predictions = np.expm1(
        prediction_array
    )

    if clip_negative:
        original_scale_predictions = np.clip(
            original_scale_predictions,
            a_min=0,
            a_max=None,
        )

    return original_scale_predictions


# ============================================================
# Model training and evaluation
# ============================================================

def train_and_evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    feature_configuration: str,
    target_configuration: str = "Original CLV",
    use_log_target: bool = False,
) -> tuple[
    Pipeline,
    dict[str, Any],
    np.ndarray,
    np.ndarray,
]:
    """
    Train a regression pipeline and evaluate its performance.

    The model is fitted using training data only. Predictions
    are generated for both the training and validation sets.

    When use_log_target=True, the model is trained using a
    log1p-transformed target. Predictions are converted back
    to the original target scale before metrics are calculated.

    Parameters
    ----------
    model_name : str
        Descriptive model name.

    pipeline : Pipeline
        Unfitted preprocessing and modelling pipeline.

    X_train : pd.DataFrame
        Training predictor variables.

    y_train : pd.Series
        Training target values in the original CLV scale.

    X_val : pd.DataFrame
        Validation predictor variables.

    y_val : pd.Series
        Validation target values in the original CLV scale.

    feature_configuration : str
        Description of the predictor configuration.

    target_configuration : str, default="Original CLV"
        Description of the target configuration.

    use_log_target : bool, default=False
        Whether to train the model using log1p-transformed CLV.

    Returns
    -------
    tuple
        Fitted pipeline, result dictionary, training predictions
        and validation predictions. Predictions are returned
        in the original CLV scale.

    Raises
    ------
    TypeError
        If the supplied objects have incorrect types.

    ValueError
        If predictor and target indices are not aligned.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError(
            "pipeline must be a scikit-learn Pipeline."
        )

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError(
            "X_train must be a pandas DataFrame."
        )

    if not isinstance(X_val, pd.DataFrame):
        raise TypeError(
            "X_val must be a pandas DataFrame."
        )

    if not isinstance(y_train, pd.Series):
        raise TypeError(
            "y_train must be a pandas Series."
        )

    if not isinstance(y_val, pd.Series):
        raise TypeError(
            "y_val must be a pandas Series."
        )

    if not X_train.index.equals(
        y_train.index
    ):
        raise ValueError(
            "X_train and y_train indices are not aligned."
        )

    if not X_val.index.equals(
        y_val.index
    ):
        raise ValueError(
            "X_val and y_val indices are not aligned."
        )

    if use_log_target:
        model_training_target = transform_target_log(
            y_train
        )

        target_configuration = "Log CLV"
    else:
        model_training_target = y_train.copy()

    pipeline.fit(
        X_train,
        model_training_target,
    )

    train_predictions_model_scale = pipeline.predict(
        X_train
    )

    validation_predictions_model_scale = pipeline.predict(
        X_val
    )

    if use_log_target:
        train_predictions = (
            inverse_transform_log_predictions(
                train_predictions_model_scale
            )
        )

        validation_predictions = (
            inverse_transform_log_predictions(
                validation_predictions_model_scale
            )
        )
    else:
        train_predictions = np.asarray(
            train_predictions_model_scale,
            dtype=float,
        )

        validation_predictions = np.asarray(
            validation_predictions_model_scale,
            dtype=float,
        )

    train_metrics = calculate_regression_metrics(
        y_true=y_train,
        y_pred=train_predictions,
    )

    validation_metrics = calculate_regression_metrics(
        y_true=y_val,
        y_pred=validation_predictions,
    )

    results = {
        "Model": model_name,
        "Feature Configuration":
            feature_configuration,
        "Target Configuration":
            target_configuration,

        "Train RMSE":
            train_metrics["RMSE"],
        "Validation RMSE":
            validation_metrics["RMSE"],

        "Train MAE":
            train_metrics["MAE"],
        "Validation MAE":
            validation_metrics["MAE"],

        "Train R²":
            train_metrics["R²"],
        "Validation R²":
            validation_metrics["R²"],
    }

    results["RMSE Gap"] = (
        results["Validation RMSE"]
        - results["Train RMSE"]
    )

    results["MAE Gap"] = (
        results["Validation MAE"]
        - results["Train MAE"]
    )

    results["R² Gap"] = (
        results["Train R²"]
        - results["Validation R²"]
    )

    return (
        pipeline,
        results,
        train_predictions,
        validation_predictions,
    )


# ============================================================
# Result comparison
# ============================================================

def create_model_comparison_table(
    results: list[dict[str, Any]],
    sort_by: str = "Validation RMSE",
    ascending: bool = True,
) -> pd.DataFrame:
    """
    Create a model comparison table.

    Parameters
    ----------
    results : list[dict[str, Any]]
        List of model evaluation dictionaries.

    sort_by : str, default="Validation RMSE"
        Metric used to order the models.

    ascending : bool, default=True
        Whether to sort the selected metric in ascending order.

    Returns
    -------
    pd.DataFrame
        Sorted model comparison table.
    """
    if not isinstance(results, list):
        raise TypeError(
            "results must be provided as a list."
        )

    if len(results) == 0:
        raise ValueError(
            "results cannot be empty."
        )

    comparison_table = pd.DataFrame(
        results
    )

    if sort_by not in comparison_table.columns:
        raise ValueError(
            f"Sort column '{sort_by}' is not available."
        )

    return (
        comparison_table
        .sort_values(
            by=sort_by,
            ascending=ascending,
        )
        .reset_index(drop=True)
    )