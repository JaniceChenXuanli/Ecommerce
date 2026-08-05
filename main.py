"""Run the end-to-end E-commerce CLV modelling workflow.

Run this file from the project root:

    python main.py
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    DATA_PATH,
    FINAL_MODEL_FILENAME,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    SELECTION_METRIC,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.data_loader import load_data, split_features_target
from src.feature_engineering import create_features
from src.models import (
    build_model_pipeline,
    calculate_regression_metrics,
    get_baseline_models,
)
from src.preprocessing import build_engineered_preprocessor


def create_data_splits(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Create reproducible 60% train, 20% validation and 20% test sets."""

    temporary_size = VALIDATION_SIZE + TEST_SIZE

    if temporary_size <= 0 or temporary_size >= 1:
        raise ValueError(
            "VALIDATION_SIZE + TEST_SIZE must be greater than 0 "
            "and less than 1."
        )

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=temporary_size,
        random_state=RANDOM_STATE,
    )

    test_share_of_temp = TEST_SIZE / temporary_size

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=test_share_of_temp,
        random_state=RANDOM_STATE,
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    )


def evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train baseline models and compare training and validation performance."""

    fitted_models: dict[str, Any] = {}
    metric_records: list[dict[str, float | str]] = []

    candidate_models = get_baseline_models()

    for model_name, estimator in candidate_models.items():
        print(f"Training {model_name}...")

        pipeline = build_model_pipeline(
            preprocessor=build_engineered_preprocessor(),
            model=estimator,
        )

        pipeline.fit(
            X_train,
            y_train,
        )

        train_predictions = pipeline.predict(
            X_train
        )

        validation_predictions = pipeline.predict(
            X_val
        )

        train_metrics = calculate_regression_metrics(
            y_train,
            train_predictions,
        )

        validation_metrics = calculate_regression_metrics(
            y_val,
            validation_predictions,
        )

        fitted_models[model_name] = pipeline

        metric_records.append({
            "Model": model_name,
            "Train RMSE": train_metrics["RMSE"],
            "Validation RMSE": validation_metrics["RMSE"],
            "Train MAE": train_metrics["MAE"],
            "Validation MAE": validation_metrics["MAE"],
            "Train R²": train_metrics["R²"],
            "Validation R²": validation_metrics["R²"],
        })

    comparison = (
        pd.DataFrame(metric_records)
        .sort_values(
            by=SELECTION_METRIC,
            ascending=True,
        )
        .reset_index(drop=True)
    )

    return fitted_models, comparison


def create_test_prediction_table(
    y_test: pd.Series,
    test_predictions: np.ndarray,
) -> pd.DataFrame:
    """Create row-level test predictions and residual values."""

    prediction_table = pd.DataFrame({
        "Actual CLV": y_test.to_numpy(),
        "Predicted CLV": test_predictions,
    })

    prediction_table["Residual"] = (
        prediction_table["Actual CLV"]
        - prediction_table["Predicted CLV"]
    )

    prediction_table["Absolute Residual"] = (
        prediction_table["Residual"].abs()
    )

    return prediction_table


def save_outputs(
    final_model: Any,
    final_model_name: str,
    comparison: pd.DataFrame,
    test_metrics: dict[str, float],
    prediction_table: pd.DataFrame,
) -> None:
    """Save the selected model and principal evaluation outputs."""

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        MODELS_DIR
        / FINAL_MODEL_FILENAME
    )

    joblib.dump(
        final_model,
        model_path,
    )

    comparison.to_csv(
        RESULTS_DIR / "final_model_comparison.csv",
        index=False,
    )

    final_test_metrics = pd.DataFrame({
        "Metric": [
            "RMSE",
            "MAE",
            "R²",
        ],
        "Value": [
            test_metrics["RMSE"],
            test_metrics["MAE"],
            test_metrics["R²"],
        ],
    })

    final_test_metrics.to_csv(
        RESULTS_DIR / "final_test_metrics.csv",
        index=False,
    )

    prediction_table.to_csv(
        RESULTS_DIR / "final_test_predictions.csv",
        index=False,
    )

    selected_model_summary = pd.DataFrame({
        "Selected Model": [
            final_model_name
        ],
        "Selection Metric": [
            SELECTION_METRIC
        ],
        "Test RMSE": [
            test_metrics["RMSE"]
        ],
        "Test MAE": [
            test_metrics["MAE"]
        ],
        "Test R²": [
            test_metrics["R²"]
        ],
        "Model Path": [
            str(model_path)
        ],
    })

    selected_model_summary.to_csv(
        RESULTS_DIR / "selected_model_summary.csv",
        index=False,
    )

    run_summary = {
        "selected_model": final_model_name,
        "selection_metric": SELECTION_METRIC,
        "test_metrics": {
            metric: float(value)
            for metric, value in test_metrics.items()
        },
        "model_path": str(model_path),
    }

    with open(
        RESULTS_DIR / "run_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            run_summary,
            file,
            indent=2,
        )

    print(f"Model saved to: {model_path}")
    print(f"Results saved to: {RESULTS_DIR}")


def main() -> None:
    """Execute the full CLV modelling workflow."""

    print("\nLoading data...")

    data = load_data(
        DATA_PATH
    )

    print(
        "Dataset shape:",
        data.shape,
    )

    X_raw, y = split_features_target(
        data
    )

    print("\nCreating engineered features...")

    X_engineered = create_features(
        X_raw
    )

    print(
        "Engineered feature shape:",
        X_engineered.shape,
    )

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = create_data_splits(
        X_engineered,
        y,
    )

    print(
        "\nSplit sizes:",
        {
            "train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
        },
    )

    print(
        "\nTraining candidate models..."
    )

    fitted_models, comparison = evaluate_models(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
    )

    print(
        "\nValidation comparison:"
    )

    print(
        comparison
        .round(4)
        .to_string(index=False)
    )

    final_model_name = comparison.loc[
        0,
        "Model",
    ]

    final_model = fitted_models[
        final_model_name
    ]

    print(
        f"\nSelected final model: "
        f"{final_model_name}"
    )

    print(
        "\nEvaluating selected model "
        "on the untouched test set..."
    )

    test_predictions = final_model.predict(
        X_test
    )

    test_metrics = calculate_regression_metrics(
        y_test,
        test_predictions,
    )

    print(
        "Final test metrics:",
        {
            metric: round(value, 4)
            for metric, value
            in test_metrics.items()
        },
    )

    prediction_table = create_test_prediction_table(
        y_test=y_test,
        test_predictions=test_predictions,
    )

    print(
        "\nSaving final model and results..."
    )

    save_outputs(
        final_model=final_model,
        final_model_name=final_model_name,
        comparison=comparison,
        test_metrics=test_metrics,
        prediction_table=prediction_table,
    )

    print(
        "\nWorkflow completed successfully."
    )


if __name__ == "__main__":
    main()