"""Model cross-validation, hyperparameter tuning, and final selection utilities.

This module implements the model-optimisation workflow developed in the
project notebook:

1. evaluate baseline models with K-fold cross-validation;
2. tune Linear Regression, Random Forest, and XGBoost with GridSearchCV;
3. evaluate tuned models on the held-out validation set;
4. compare baseline and tuned configurations;
5. select the final model using validation RMSE.

The functions accept pandas feature matrices and targets, so the module can be
called from ``main.py`` without depending on notebook variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.models import (
    build_model_pipeline,
    calculate_regression_metrics,
)
from src.preprocessing import build_engineered_preprocessor


DEFAULT_SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


@dataclass
class TuningResult:
    """Container for one model's hyperparameter-tuning outputs."""

    model_name: str
    grid_search: GridSearchCV
    best_model: Pipeline
    cv_summary: pd.DataFrame
    validation_metrics: dict[str, float]
    validation_predictions: Any


def create_cv_strategy(
    n_splits: int = 5,
    random_state: int = 42,
) -> KFold:
    """Create the reproducible K-fold strategy used throughout the project."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    return KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def get_tuning_models(
    random_state: int = 42,
) -> dict[str, BaseEstimator]:
    """Return fresh estimator instances for hyperparameter tuning."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            random_state=random_state,
            n_jobs=1,
        ),
        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=1,
        ),
    }


def get_parameter_grids() -> dict[str, dict[str, list[Any]]]:
    """Return the parameter grids used in the notebook optimisation workflow."""
    return {
        "Linear Regression": {
            "model__fit_intercept": [True, False],
            "model__positive": [True, False],
        },
        "Random Forest": {
            "model__n_estimators": [200, 300],
            "model__max_depth": [6, 8, 10, 12],
            "model__min_samples_split": [5, 10, 20],
            "model__min_samples_leaf": [2, 5, 10],
            "model__max_features": [0.6, 0.8],
        },
        "XGBoost": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.03, 0.05],
            "model__max_depth": [2, 3, 4],
            "model__min_child_weight": [1, 5],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
            "model__reg_alpha": [0, 0.1],
            "model__reg_lambda": [1, 5],
        },
    }


def build_tuning_pipeline(
    model: BaseEstimator,
) -> Pipeline:
    """Combine the engineered preprocessor and estimator in one pipeline."""
    return build_model_pipeline(
        preprocessor=build_engineered_preprocessor(),
        model=model,
    )


def cross_validate_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
) -> dict[str, Any]:
    """Evaluate one pipeline using train and held-out fold metrics."""
    _validate_alignment(X_train, y_train, dataset_name="training")

    return cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=list(DEFAULT_SCORING.values()),
        return_train_score=True,
        n_jobs=-1,
    )


def summarise_cross_validation(
    cv_results: Mapping[str, Any],
) -> pd.DataFrame:
    """Convert raw ``cross_validate`` output into an interpretable table."""
    summary = pd.DataFrame(
        {
            "Metric": [
                "Train RMSE",
                "Validation RMSE",
                "Train MAE",
                "Validation MAE",
                "Train R²",
                "Validation R²",
            ],
            "Mean": [
                -cv_results["train_neg_root_mean_squared_error"].mean(),
                -cv_results["test_neg_root_mean_squared_error"].mean(),
                -cv_results["train_neg_mean_absolute_error"].mean(),
                -cv_results["test_neg_mean_absolute_error"].mean(),
                cv_results["train_r2"].mean(),
                cv_results["test_r2"].mean(),
            ],
            "Standard Deviation": [
                cv_results["train_neg_root_mean_squared_error"].std(),
                cv_results["test_neg_root_mean_squared_error"].std(),
                cv_results["train_neg_mean_absolute_error"].std(),
                cv_results["test_neg_mean_absolute_error"].std(),
                cv_results["train_r2"].std(),
                cv_results["test_r2"].std(),
            ],
        }
    )
    return summary


def extract_cv_results(summary_df: pd.DataFrame) -> dict[str, float]:
    """Extract CV metrics and calculate train-validation gaps."""
    required = {"Metric", "Mean"}
    missing = required.difference(summary_df.columns)
    if missing:
        raise ValueError(
            f"Cross-validation summary is missing columns: {sorted(missing)}"
        )

    indexed = summary_df.set_index("Metric")

    train_rmse = float(indexed.loc["Train RMSE", "Mean"])
    validation_rmse = float(indexed.loc["Validation RMSE", "Mean"])
    train_mae = float(indexed.loc["Train MAE", "Mean"])
    validation_mae = float(indexed.loc["Validation MAE", "Mean"])
    train_r2 = float(indexed.loc["Train R²", "Mean"])
    validation_r2 = float(indexed.loc["Validation R²", "Mean"])

    return {
        "Train RMSE": train_rmse,
        "Validation RMSE": validation_rmse,
        "RMSE Gap": validation_rmse - train_rmse,
        "Train MAE": train_mae,
        "Validation MAE": validation_mae,
        "MAE Gap": validation_mae - train_mae,
        "Train R²": train_r2,
        "Validation R²": validation_r2,
        "R² Gap": train_r2 - validation_r2,
    }


def create_cv_comparison(
    summaries: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Combine CV summaries for several models into one comparison table."""
    if not summaries:
        raise ValueError("At least one model summary is required.")

    return pd.DataFrame(
        {
            model_name: extract_cv_results(summary)
            for model_name, summary in summaries.items()
        }
    )


def run_grid_search(
    model_name: str,
    pipeline: Pipeline,
    param_grid: Mapping[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
    verbose: int = 1,
) -> GridSearchCV:
    """Fit GridSearchCV and return the completed search object."""
    _validate_alignment(X_train, y_train, dataset_name="training")

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=dict(param_grid),
        scoring="neg_root_mean_squared_error",
        cv=cv,
        refit=True,
        return_train_score=True,
        n_jobs=-1,
        verbose=verbose,
    )
    search.fit(X_train, y_train)

    print(f"{model_name} best parameters: {search.best_params_}")
    print(f"{model_name} best CV RMSE: {-search.best_score_:.4f}")
    return search


def summarise_grid_search(
    grid_search: GridSearchCV,
    top_n: int | None = 10,
) -> pd.DataFrame:
    """Create a ranked and readable hyperparameter-search summary."""
    if not hasattr(grid_search, "cv_results_"):
        raise ValueError("GridSearchCV must be fitted before it is summarised.")

    results = pd.DataFrame(grid_search.cv_results_)

    summary = results[
        [
            "params",
            "mean_train_score",
            "mean_test_score",
            "std_test_score",
            "rank_test_score",
        ]
    ].copy()

    summary["Mean Train RMSE"] = -summary["mean_train_score"]
    summary["Mean CV RMSE"] = -summary["mean_test_score"]
    summary["CV RMSE Std"] = summary["std_test_score"]
    summary["RMSE Gap"] = (
        summary["Mean CV RMSE"] - summary["Mean Train RMSE"]
    )

    parameter_columns = summary.pop("params").apply(pd.Series)

    display = pd.concat(
        [
            parameter_columns,
            summary[
                [
                    "rank_test_score",
                    "Mean Train RMSE",
                    "Mean CV RMSE",
                    "CV RMSE Std",
                    "RMSE Gap",
                ]
            ],
        ],
        axis=1,
    )

    display = (
        display.sort_values("rank_test_score")
        .reset_index(drop=True)
        .rename(columns={"rank_test_score": "Rank"})
    )

    if top_n is not None:
        if top_n < 1:
            raise ValueError("top_n must be at least 1 or None.")
        display = display.head(top_n)

    return display


def evaluate_pipeline(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str = "validation",
) -> tuple[dict[str, float], Any]:
    """Generate predictions and calculate RMSE, MAE, and R²."""
    _validate_alignment(X, y, dataset_name=dataset_name)

    predictions = model.predict(X)
    metrics = calculate_regression_metrics(y, predictions)
    return metrics, predictions


def compare_baseline_and_tuned(
    baseline_metrics: Mapping[str, float],
    tuned_metrics: Mapping[str, float],
) -> pd.DataFrame:
    """Compare baseline and tuned validation results for one algorithm."""
    required_metrics = ("RMSE", "MAE", "R²")
    for name, metrics in (
        ("baseline", baseline_metrics),
        ("tuned", tuned_metrics),
    ):
        missing = [metric for metric in required_metrics if metric not in metrics]
        if missing:
            raise KeyError(f"{name} metrics are missing keys: {missing}")

    comparison = pd.DataFrame(
        {
            "Metric": [
                "Validation RMSE",
                "Validation MAE",
                "Validation R²",
            ],
            "Baseline": [
                baseline_metrics["RMSE"],
                baseline_metrics["MAE"],
                baseline_metrics["R²"],
            ],
            "Tuned": [
                tuned_metrics["RMSE"],
                tuned_metrics["MAE"],
                tuned_metrics["R²"],
            ],
        }
    )
    comparison["Difference"] = comparison["Tuned"] - comparison["Baseline"]
    return comparison


def select_preferred_configuration(
    baseline_model: Pipeline,
    tuned_model: Pipeline,
    baseline_metrics: Mapping[str, float],
    tuned_metrics: Mapping[str, float],
) -> tuple[Pipeline, str]:
    """Retain the configuration with the lower held-out validation RMSE."""
    if tuned_metrics["RMSE"] < baseline_metrics["RMSE"]:
        return tuned_model, "Tuned"
    return baseline_model, "Baseline"


def create_final_model_comparison(
    retained_metrics: Mapping[str, Mapping[str, float]],
) -> pd.DataFrame:
    """Rank retained models using held-out validation metrics."""
    if not retained_metrics:
        raise ValueError("At least one retained model is required.")

    rows = []
    for model_name, metrics in retained_metrics.items():
        rows.append(
            {
                "Model": model_name,
                "Validation RMSE": metrics["RMSE"],
                "Validation MAE": metrics["MAE"],
                "Validation R²": metrics["R²"],
            }
        )

    comparison = pd.DataFrame(rows)

    comparison["RMSE Rank"] = (
        comparison["Validation RMSE"]
        .rank(method="min", ascending=True)
        .astype(int)
    )
    comparison["MAE Rank"] = (
        comparison["Validation MAE"]
        .rank(method="min", ascending=True)
        .astype(int)
    )
    comparison["R² Rank"] = (
        comparison["Validation R²"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    return (
        comparison.sort_values("Validation RMSE")
        .reset_index(drop=True)
    )


def select_final_model(
    retained_models: Mapping[str, Pipeline],
    final_comparison: pd.DataFrame,
) -> tuple[str, Pipeline]:
    """Select the model with the lowest held-out validation RMSE."""
    if final_comparison.empty:
        raise ValueError("The final comparison table is empty.")

    model_name = str(
        final_comparison.sort_values("Validation RMSE")
        .iloc[0]["Model"]
    )
    if model_name not in retained_models:
        raise KeyError(f"No fitted pipeline was supplied for {model_name!r}.")

    return model_name, retained_models[model_name]


def optimise_model(
    model_name: str,
    model: BaseEstimator,
    param_grid: Mapping[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv: KFold,
    verbose: int = 1,
) -> TuningResult:
    """Run the complete tuning and validation workflow for one model."""
    pipeline = build_tuning_pipeline(model)

    search = run_grid_search(
        model_name=model_name,
        pipeline=pipeline,
        param_grid=param_grid,
        X_train=X_train,
        y_train=y_train,
        cv=cv,
        verbose=verbose,
    )

    best_model = search.best_estimator_
    validation_metrics, validation_predictions = evaluate_pipeline(
        model=best_model,
        X=X_val,
        y=y_val,
        dataset_name="validation",
    )

    return TuningResult(
        model_name=model_name,
        grid_search=search,
        best_model=best_model,
        cv_summary=summarise_grid_search(search),
        validation_metrics=validation_metrics,
        validation_predictions=validation_predictions,
    )


def _validate_alignment(
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str,
) -> None:
    """Validate row counts and pandas index alignment."""
    if len(X) != len(y):
        raise ValueError(
            f"{dataset_name.title()} feature and target row counts differ: "
            f"{len(X)} vs {len(y)}."
        )

    if hasattr(X, "index") and hasattr(y, "index"):
        if not X.index.equals(y.index):
            raise ValueError(
                f"{dataset_name.title()} feature and target indices "
                "are not aligned."
            )
