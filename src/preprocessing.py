"""
Preprocessing utilities for the Customer Lifetime Value regression project.

This module supports:

- Preparing predictor variables and the target variable
- Preventing target leakage
- Creating optional engineered features
- Validating feature assignments
- Creating consistent train-validation-test splits
- Imputing missing values
- Scaling numerical features
- Encoding categorical features
- Retrieving processed feature names
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


# ============================================================
# Project configuration
# ============================================================

TARGET_COLUMN = "estimated_lifetime_value"

# This feature was created from the target during EDA.
# It must be excluded from the predictor matrix to prevent leakage.
TARGET_DERIVED_COLUMNS = [
    "log_estimated_lifetime_value"
]

ORIGINAL_NUMERICAL_FEATURES = [
    "total_purchase_count",
    "average_order_value",
    "days_since_first_purchase",
    "days_since_last_purchase",
    "product_category_diversity",
]

ENGINEERED_NUMERICAL_FEATURES = [
    "estimated_historical_spend",
    "annualised_purchase_frequency",
    "recency_ratio",
]

CATEGORICAL_FEATURES = [
    "loyalty_program_membership"
]


# ============================================================
# Data container
# ============================================================

@dataclass
class DataSplits:
    """
    Store training, validation, and test datasets.
    """

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame

    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


# ============================================================
# Feature engineering
# ============================================================

def create_features(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Create candidate customer behavioural features.

    Parameters
    ----------
    data:
        DataFrame containing the original predictor variables.

    Returns
    -------
    pd.DataFrame
        Copy of the input DataFrame with engineered features added.
    """
    required_columns = {
        "total_purchase_count",
        "average_order_value",
        "days_since_first_purchase",
        "days_since_last_purchase",
    }

    missing_columns = required_columns.difference(
        data.columns
    )

    if missing_columns:
        raise ValueError(
            "Cannot create engineered features. "
            f"Missing columns: {sorted(missing_columns)}"
        )

    engineered_data = data.copy()

    # Approximate cumulative customer spending
    engineered_data["estimated_historical_spend"] = (
        engineered_data["total_purchase_count"]
        * engineered_data["average_order_value"]
    )

    # Prevent division by zero
    tenure_days = (
        engineered_data["days_since_first_purchase"]
        .clip(lower=1)
    )

    tenure_years = tenure_days / 365.25

    # Approximate number of purchases made per year
    engineered_data[
        "annualised_purchase_frequency"
    ] = (
        engineered_data["total_purchase_count"]
        / tenure_years
    )

    # Recency relative to total customer tenure
    engineered_data["recency_ratio"] = (
        engineered_data["days_since_last_purchase"]
        / tenure_days
    )

    return engineered_data


# ============================================================
# Predictor and target preparation
# ============================================================

def prepare_features_and_target(
    data: pd.DataFrame,
    use_engineered_features: bool = False
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate predictors and target while preventing target leakage.

    Parameters
    ----------
    data:
        Complete project DataFrame.

    use_engineered_features:
        If True, add candidate engineered features.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        Predictor matrix and target variable.
    """
    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' was not found."
        )

    columns_to_drop = [TARGET_COLUMN]

    for column in TARGET_DERIVED_COLUMNS:
        if column in data.columns:
            columns_to_drop.append(column)

    X = data.drop(
        columns=columns_to_drop
    ).copy()

    y = data[TARGET_COLUMN].copy()

    if use_engineered_features:
        X = create_features(X)

    return X, y


# ============================================================
# Feature validation
# ============================================================

def validate_feature_columns(
    data: pd.DataFrame,
    numerical_features: Sequence[str],
    categorical_features: Sequence[str]
) -> None:
    """
    Confirm that all predictors are assigned to a preprocessing group.

    Raises
    ------
    ValueError
        If configured features are missing, duplicated, or unassigned.
    """
    listed_features = (
        list(numerical_features)
        + list(categorical_features)
    )

    duplicate_features = [
        feature
        for feature in set(listed_features)
        if listed_features.count(feature) > 1
    ]

    if duplicate_features:
        raise ValueError(
            "The following features were assigned more than once: "
            f"{duplicate_features}"
        )

    missing_features = [
        feature
        for feature in listed_features
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            "The following configured features are missing: "
            f"{missing_features}"
        )

    unassigned_features = [
        column
        for column in data.columns
        if column not in listed_features
    ]

    if unassigned_features:
        raise ValueError(
            "The following predictors have not been assigned "
            f"to a preprocessing group: {unassigned_features}"
        )


# ============================================================
# Consistent data splitting
# ============================================================

def create_split_indices(
    index: pd.Index,
    validation_size: float = 0.20,
    test_size: float = 0.20,
    random_state: int = 42
) -> tuple[pd.Index, pd.Index, pd.Index]:
    """
    Split row indices into training, validation, and test groups.

    Splitting the row indices once allows the original and engineered
    feature sets to use exactly the same observations.
    """
    if validation_size <= 0:
        raise ValueError(
            "validation_size must be greater than zero."
        )

    if test_size <= 0:
        raise ValueError(
            "test_size must be greater than zero."
        )

    temporary_size = validation_size + test_size

    if temporary_size >= 1:
        raise ValueError(
            "validation_size + test_size must be less than one."
        )

    train_idx, temp_idx = train_test_split(
        index,
        test_size=temporary_size,
        random_state=random_state
    )

    test_fraction_of_temp = (
        test_size / temporary_size
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_fraction_of_temp,
        random_state=random_state
    )

    return train_idx, val_idx, test_idx


def apply_split_indices(
    X: pd.DataFrame,
    y: pd.Series,
    train_idx: pd.Index,
    val_idx: pd.Index,
    test_idx: pd.Index
) -> DataSplits:
    """
    Apply shared row indices to predictors and target.
    """
    if not X.index.equals(y.index):
        raise ValueError(
            "X and y must have matching indices."
        )

    splits = DataSplits(
        X_train=X.loc[train_idx].copy(),
        X_val=X.loc[val_idx].copy(),
        X_test=X.loc[test_idx].copy(),
        y_train=y.loc[train_idx].copy(),
        y_val=y.loc[val_idx].copy(),
        y_test=y.loc[test_idx].copy(),
    )

    validate_split_alignment(splits)

    return splits


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    validation_size: float = 0.20,
    test_size: float = 0.20,
    random_state: int = 42
) -> DataSplits:
    """
    Create and apply train-validation-test split indices.
    """
    train_idx, val_idx, test_idx = (
        create_split_indices(
            index=X.index,
            validation_size=validation_size,
            test_size=test_size,
            random_state=random_state
        )
    )

    return apply_split_indices(
        X=X,
        y=y,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx
    )


def validate_split_alignment(
    splits: DataSplits
) -> None:
    """
    Confirm that predictors and target values remain aligned.
    """
    if not splits.X_train.index.equals(
        splits.y_train.index
    ):
        raise ValueError(
            "Training predictors and targets are not aligned."
        )

    if not splits.X_val.index.equals(
        splits.y_val.index
    ):
        raise ValueError(
            "Validation predictors and targets are not aligned."
        )

    if not splits.X_test.index.equals(
        splits.y_test.index
    ):
        raise ValueError(
            "Test predictors and targets are not aligned."
        )


# ============================================================
# Preprocessing pipeline construction
# ============================================================

def build_preprocessor(
    numerical_features: Sequence[str],
    categorical_features: Sequence[str]
) -> ColumnTransformer:
    """
    Build a reusable preprocessing pipeline.

    Numerical processing:
        1. Median imputation
        2. Standard scaling

    Categorical processing:
        1. Most-frequent imputation
        2. One-hot encoding

    Parameters
    ----------
    numerical_features:
        Names of numerical predictor columns.

    categorical_features:
        Names of categorical predictor columns.

    Returns
    -------
    ColumnTransformer
        Unfitted preprocessing pipeline.
    """
    if not numerical_features:
        raise ValueError(
            "At least one numerical feature is required."
        )

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_pipeline,
                list(numerical_features)
            ),
            (
                "cat",
                categorical_pipeline,
                list(categorical_features)
            )
        ],
        remainder="drop",
        verbose_feature_names_out=True
    )


def build_original_preprocessor() -> ColumnTransformer:
    """
    Build a preprocessor for the original feature set.
    """
    return build_preprocessor(
        numerical_features=ORIGINAL_NUMERICAL_FEATURES,
        categorical_features=CATEGORICAL_FEATURES
    )


def build_engineered_preprocessor() -> ColumnTransformer:
    """
    Build a preprocessor for the engineered feature set.
    """
    all_engineered_numerical_features = (
        ORIGINAL_NUMERICAL_FEATURES
        + ENGINEERED_NUMERICAL_FEATURES
    )

    return build_preprocessor(
        numerical_features=all_engineered_numerical_features,
        categorical_features=CATEGORICAL_FEATURES
    )


# ============================================================
# Processed feature-name helper
# ============================================================

def get_processed_feature_names(
    fitted_preprocessor: ColumnTransformer
) -> list[str]:
    """
    Return transformed feature names from a fitted preprocessor.
    """
    check_is_fitted(fitted_preprocessor)

    return (
        fitted_preprocessor
        .get_feature_names_out()
        .tolist()
    )

