"""
Feature engineering utilities for the Customer Lifetime Value project.

This module is responsible for:

- creating business-informed customer behavioural features;
- validating engineered feature values;
- preventing invalid values such as missing or infinite outputs.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


ENGINEERED_NUMERICAL_FEATURES = [
    "estimated_historical_spend",
    "annualised_purchase_frequency",
    "recency_ratio",
]


REQUIRED_FEATURE_COLUMNS = [
    "total_purchase_count",
    "average_order_value",
    "days_since_first_purchase",
    "days_since_last_purchase",
]


def create_features(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create customer behavioural features for CLV modelling.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing the original predictor variables.

    Returns
    -------
    pd.DataFrame
        Copy of the input data with additional engineered features.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    missing_columns = [
        column
        for column in REQUIRED_FEATURE_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Cannot create engineered features. "
            f"Missing columns: {missing_columns}"
        )

    engineered_data = data.copy()

    engineered_data["estimated_historical_spend"] = (
        engineered_data["total_purchase_count"]
        * engineered_data["average_order_value"]
    )

    tenure_days = (
        engineered_data["days_since_first_purchase"]
        .clip(lower=1)
    )

    tenure_years = tenure_days / 365.25

    engineered_data["annualised_purchase_frequency"] = (
        engineered_data["total_purchase_count"]
        / tenure_years
    )

    invalid_source_recency = (
        engineered_data["days_since_last_purchase"]
        > tenure_days
    )

    if invalid_source_recency.any():
        invalid_count = int(
            invalid_source_recency.sum()
        )

        warnings.warn(
            f"{invalid_count} row(s) have "
            "days_since_last_purchase greater than "
            "days_since_first_purchase. "
            "The values were capped at customer tenure "
            "before calculating recency_ratio.",
            UserWarning,
        )

    adjusted_recency_days = (
        engineered_data["days_since_last_purchase"]
        .clip(lower=0)
    )

    adjusted_recency_days = np.minimum(
        adjusted_recency_days,
        tenure_days,
    )

    engineered_data["recency_ratio"] = (
        adjusted_recency_days
        / tenure_days
    )

    validate_engineered_features(
        engineered_data
    )

    return engineered_data


def validate_engineered_features(
    data: pd.DataFrame,
) -> None:
    """
    Validate the engineered feature values.
    """
    missing_columns = [
        column
        for column in ENGINEERED_NUMERICAL_FEATURES
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Engineered feature validation failed. "
            f"Missing columns: {missing_columns}"
        )

    engineered_values = data[
        ENGINEERED_NUMERICAL_FEATURES
    ]

    non_numeric_columns = [
        column
        for column in ENGINEERED_NUMERICAL_FEATURES
        if not pd.api.types.is_numeric_dtype(
            engineered_values[column]
        )
    ]

    if non_numeric_columns:
        raise ValueError(
            "Engineered features must be numeric. "
            f"Invalid columns: {non_numeric_columns}"
        )

    null_counts = engineered_values.isna().sum()

    columns_with_nulls = (
        null_counts[
            null_counts > 0
        ]
        .to_dict()
    )

    if columns_with_nulls:
        raise ValueError(
            "Missing values found in engineered features: "
            f"{columns_with_nulls}"
        )

    infinite_mask = np.isinf(
        engineered_values.to_numpy(
            dtype=float
        )
    )

    if infinite_mask.any():
        infinite_columns = (
            engineered_values.columns[
                infinite_mask.any(axis=0)
            ]
            .tolist()
        )

        raise ValueError(
            "Infinite values found in engineered features: "
            f"{infinite_columns}"
        )

    non_negative_features = [
        "estimated_historical_spend",
        "annualised_purchase_frequency",
    ]

    invalid_negative_counts = {
        column: int(
            (data[column] < 0).sum()
        )
        for column in non_negative_features
        if (data[column] < 0).any()
    }

    if invalid_negative_counts:
        raise ValueError(
            "Negative values found in features that must "
            "be non-negative: "
            f"{invalid_negative_counts}"
        )

    invalid_recency_ratio = (
        (data["recency_ratio"] < 0)
        | (data["recency_ratio"] > 1)
    )

    if invalid_recency_ratio.any():
        invalid_count = int(
            invalid_recency_ratio.sum()
        )

        raise ValueError(
            "recency_ratio must be between 0 and 1. "
            f"Invalid rows: {invalid_count}"
        )

    constant_features = [
        column
        for column in ENGINEERED_NUMERICAL_FEATURES
        if data[column].nunique(
            dropna=False
        ) <= 1
    ]

    if constant_features:
        raise ValueError(
            "Constant engineered features detected: "
            f"{constant_features}"
        )


def get_engineered_feature_quality_report(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce a summary report for engineered features.
    """
    missing_columns = [
        column
        for column in ENGINEERED_NUMERICAL_FEATURES
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Cannot create feature quality report. "
            f"Missing columns: {missing_columns}"
        )

    report_rows = []

    for column in ENGINEERED_NUMERICAL_FEATURES:
        values = data[column]

        report_rows.append(
            {
                "Feature": column,
                "Missing Values": int(
                    values.isna().sum()
                ),
                "Infinite Values": int(
                    np.isinf(
                        values.to_numpy(
                            dtype=float
                        )
                    ).sum()
                ),
                "Unique Values": int(
                    values.nunique(
                        dropna=False
                    )
                ),
                "Minimum": values.min(),
                "Maximum": values.max(),
                "Mean": values.mean(),
                "Standard Deviation": values.std(),
            }
        )

    return pd.DataFrame(
        report_rows
    )