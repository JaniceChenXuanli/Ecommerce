"""Data loading and validation utilities for the CLV project."""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from config import (
    ALLOWED_LOYALTY_VALUES,
    NUMERICAL_COLUMNS,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)


def load_data(file_path: str | Path) -> pd.DataFrame:
    """Load and validate the customer CLV dataset."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path.resolve()}"
        )

    if path.suffix.lower() != ".csv":
        raise ValueError(
            f"Expected a CSV file, received: {path.suffix}"
        )

    data = pd.read_csv(path)

    validate_dataset(data)

    return data


def validate_dataset(data: pd.DataFrame) -> None:
    """Validate columns, data types, missing values and basic ranges."""
    if data.empty:
        raise ValueError("The dataset is empty.")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    unexpected_columns = [
        column
        for column in data.columns
        if column not in REQUIRED_COLUMNS
    ]

    if unexpected_columns:
        raise ValueError(
            f"Unexpected columns: {unexpected_columns}"
        )

    missing_counts = (
        data[REQUIRED_COLUMNS]
        .isna()
        .sum()
    )

    missing_counts = missing_counts[
        missing_counts > 0
    ]

    if not missing_counts.empty:
        raise ValueError(
            "Missing values detected: "
            f"{missing_counts.to_dict()}"
        )

    numerical_fields = (
        NUMERICAL_COLUMNS
        + [TARGET_COLUMN]
    )

    non_numeric_columns = [
        column
        for column in numerical_fields
        if not pd.api.types.is_numeric_dtype(
            data[column]
        )
    ]

    if non_numeric_columns:
        raise TypeError(
            "Expected numeric data in columns: "
            f"{non_numeric_columns}"
        )

    numeric_values = data[
        numerical_fields
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Numerical columns contain non-finite values."
        )

    non_negative_columns = [
        "total_purchase_count",
        "average_order_value",
        "days_since_first_purchase",
        "days_since_last_purchase",
        "product_category_diversity",
        TARGET_COLUMN,
    ]

    invalid_negative = {
        column: int((data[column] < 0).sum())
        for column in non_negative_columns
        if (data[column] < 0).any()
    }

    if invalid_negative:
        raise ValueError(
            "Negative values detected in non-negative fields: "
            f"{invalid_negative}"
        )

    # Retain the original 1,000 rows but report the anomaly.
    invalid_recency = (
        data["days_since_last_purchase"]
        > data["days_since_first_purchase"]
    )

    invalid_recency_count = int(
        invalid_recency.sum()
    )

    if invalid_recency_count > 0:
        warnings.warn(
            "Detected "
            f"{invalid_recency_count} row(s) where "
            "days_since_last_purchase exceeds "
            "days_since_first_purchase. "
            "The row(s) are retained for consistency "
            "with the original 1,000-row analysis.",
            UserWarning,
        )

    allowed_values = set(
        ALLOWED_LOYALTY_VALUES
    )

    observed_values = set(
        data["loyalty_program_membership"]
        .astype(str)
        .unique()
    )

    invalid_categories = sorted(
        observed_values - allowed_values
    )

    if invalid_categories:
        raise ValueError(
            "Unexpected loyalty membership values: "
            f"{invalid_categories}"
        )

    duplicate_count = int(
        data.duplicated().sum()
    )

    if duplicate_count > 0:
        raise ValueError(
            f"Duplicate rows detected: {duplicate_count}"
        )


def split_features_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate raw predictors and the CLV target."""
    X = data.drop(
        columns=[TARGET_COLUMN]
    ).copy()

    y = data[
        TARGET_COLUMN
    ].copy()

    return X, y