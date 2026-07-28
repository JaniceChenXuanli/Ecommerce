"""
Preprocessing utilities for the Customer Lifetime Value regression project.

This module is responsible for:

- separating predictors from the target;
- preventing target leakage;
- optionally adding engineered features;
- validating feature group assignments;
- creating consistent train-validation-test partitions;
- imputing missing values;
- scaling numerical variables;
- encoding categorical variables;
- retrieving processed feature names.

Feature creation and engineered-feature validation are handled in
src.feature_engineering.
"""

from __future__ import annotations

import warnings

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from src.feature_engineering import (
    ENGINEERED_NUMERICAL_FEATURES,
    create_features,
)


# ============================================================
# Project configuration
# ============================================================

TARGET_COLUMN = "estimated_lifetime_value"

TARGET_DERIVED_COLUMNS = [
    "log_estimated_lifetime_value",
]


ORIGINAL_NUMERICAL_FEATURES = [
    "total_purchase_count",
    "average_order_value",
    "days_since_first_purchase",
    "days_since_last_purchase",
    "product_category_diversity",
]


CATEGORICAL_FEATURES = [
    "loyalty_program_membership",
]


# ============================================================
# Data container
# ============================================================

@dataclass
class DataSplits:
    """
    Store train-validation-test predictor and target datasets.

    Attributes
    ----------
    X_train : pd.DataFrame
        Training predictors.

    X_val : pd.DataFrame
        Validation predictors.

    X_test : pd.DataFrame
        Test predictors.

    y_train : pd.Series
        Training target.

    y_val : pd.Series
        Validation target.

    y_test : pd.Series
        Test target.
    """

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame

    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


# ============================================================
# Feature and target preparation
# ============================================================

def prepare_features_and_target(
    data: pd.DataFrame,
    use_engineered_features: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate predictor variables from the target variable.

    The target and any target-derived columns are removed from
    the predictors to prevent target leakage.

    Engineered features are optionally added using the
    create_features function from src.feature_engineering.

    Parameters
    ----------
    data : pd.DataFrame
        Complete project dataset.

    use_engineered_features : bool, default=False
        Whether to create and include engineered features.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        Predictor DataFrame and target Series.

    Raises
    ------
    TypeError
        If data is not a pandas DataFrame.

    ValueError
        If the target column is missing or contains null values.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' is missing."
        )

    if data[TARGET_COLUMN].isna().any():
        missing_target_count = int(
            data[TARGET_COLUMN].isna().sum()
        )

        raise ValueError(
            f"Target column '{TARGET_COLUMN}' contains "
            f"{missing_target_count} missing value(s)."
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
# Train-validation-test splitting
# ============================================================

def create_split_indices(
    index: pd.Index,
    validation_size: float = 0.20,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.Index, pd.Index, pd.Index]:
    """
    Split row indices into training, validation and test groups.

    The same indices can be reused for the original and
    engineered feature sets. This ensures that both feature
    configurations use identical customer observations.

    Parameters
    ----------
    index : pd.Index
        Row indices to split.

    validation_size : float, default=0.20
        Proportion of the full dataset assigned to validation.

    test_size : float, default=0.20
        Proportion of the full dataset assigned to testing.

    random_state : int, default=42
        Seed used to make the split reproducible.

    Returns
    -------
    tuple[pd.Index, pd.Index, pd.Index]
        Training, validation and test indices.
    """
    if not isinstance(index, pd.Index):
        raise TypeError(
            "index must be a pandas Index."
        )

    if len(index) == 0:
        raise ValueError(
            "index cannot be empty."
        )

    if not 0 < validation_size < 1:
        raise ValueError(
            "validation_size must be between 0 and 1."
        )

    if not 0 < test_size < 1:
        raise ValueError(
            "test_size must be between 0 and 1."
        )

    if validation_size + test_size >= 1:
        raise ValueError(
            "validation_size plus test_size must be less than 1."
        )

    temporary_size = (
        validation_size
        + test_size
    )

    train_idx, temporary_idx = train_test_split(
        index,
        test_size=temporary_size,
        random_state=random_state,
        shuffle=True,
    )

    relative_test_size = (
        test_size
        / temporary_size
    )

    val_idx, test_idx = train_test_split(
        temporary_idx,
        test_size=relative_test_size,
        random_state=random_state,
        shuffle=True,
    )

    return (
        pd.Index(train_idx),
        pd.Index(val_idx),
        pd.Index(test_idx),
    )


def apply_split_indices(
    X: pd.DataFrame,
    y: pd.Series,
    train_idx: pd.Index,
    val_idx: pd.Index,
    test_idx: pd.Index,
) -> DataSplits:
    """
    Apply shared row indices to predictors and target.

    Parameters
    ----------
    X : pd.DataFrame
        Predictor variables.

    y : pd.Series
        Target variable.

    train_idx : pd.Index
        Training row indices.

    val_idx : pd.Index
        Validation row indices.

    test_idx : pd.Index
        Test row indices.

    Returns
    -------
    DataSplits
        Container holding the predictor and target partitions.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "X must be a pandas DataFrame."
        )

    if not isinstance(y, pd.Series):
        raise TypeError(
            "y must be a pandas Series."
        )

    all_split_indices = (
        train_idx
        .append(val_idx)
        .append(test_idx)
    )

    missing_from_X = all_split_indices.difference(
        X.index
    )

    missing_from_y = all_split_indices.difference(
        y.index
    )

    if len(missing_from_X) > 0:
        raise ValueError(
            "Some split indices are missing from X."
        )

    if len(missing_from_y) > 0:
        raise ValueError(
            "Some split indices are missing from y."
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


def validate_split_alignment(
    splits: DataSplits,
) -> None:
    """
    Confirm that predictor and target indices are aligned.

    Parameters
    ----------
    splits : DataSplits
        Train-validation-test datasets.

    Raises
    ------
    TypeError
        If splits is not a DataSplits object.

    ValueError
        If the indices of any predictor and target pair differ.
    """
    if not isinstance(splits, DataSplits):
        raise TypeError(
            "splits must be a DataSplits object."
        )

    split_pairs = {
        "training": (
            splits.X_train.index,
            splits.y_train.index,
        ),
        "validation": (
            splits.X_val.index,
            splits.y_val.index,
        ),
        "test": (
            splits.X_test.index,
            splits.y_test.index,
        ),
    }

    for split_name, (
        predictor_index,
        target_index,
    ) in split_pairs.items():

        if not predictor_index.equals(target_index):
            raise ValueError(
                f"{split_name.capitalize()} predictor "
                "and target indices are not aligned."
            )


# ============================================================
# Feature group validation
# ============================================================

def validate_feature_columns(
    data: pd.DataFrame,
    numerical_features: list[str],
    categorical_features: list[str],
) -> None:
    """
    Validate predictor assignments to preprocessing groups.

    The function checks for:

    - duplicate feature assignments;
    - configured features missing from the dataset;
    - dataset columns not assigned to a preprocessing group.

    Parameters
    ----------
    data : pd.DataFrame
        Predictor DataFrame.

    numerical_features : list[str]
        Numerical predictor names.

    categorical_features : list[str]
        Categorical predictor names.

    Raises
    ------
    TypeError
        If data is not a pandas DataFrame.

    ValueError
        If feature assignments are duplicated or incomplete.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "data must be a pandas DataFrame."
        )

    listed_features = (
        numerical_features
        + categorical_features
    )

    duplicate_features = sorted(
        {
            feature
            for feature in listed_features
            if listed_features.count(feature) > 1
        }
    )

    if duplicate_features:
        raise ValueError(
            "Features assigned more than once: "
            f"{duplicate_features}"
        )

    missing_features = sorted(
        [
            feature
            for feature in listed_features
            if feature not in data.columns
        ]
    )

    if missing_features:
        raise ValueError(
            "Configured features missing from data: "
            f"{missing_features}"
        )

    unassigned_features = sorted(
        [
            column
            for column in data.columns
            if column not in listed_features
        ]
    )

    if unassigned_features:
        raise ValueError(
            "Predictor columns have not been assigned "
            "to a preprocessing group: "
            f"{unassigned_features}"
        )


# ============================================================
# Preprocessing transformers
# ============================================================

def build_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """
    Build the numerical and categorical preprocessing pipeline.

    Numerical processing:

    1. Median imputation.
    2. Standard scaling.

    Categorical processing:

    1. Most-frequent-value imputation.
    2. One-hot encoding.

    Parameters
    ----------
    numerical_features : list[str]
        Numerical predictor names.

    categorical_features : list[str]
        Categorical predictor names.

    Returns
    -------
    ColumnTransformer
        Unfitted preprocessing transformer.
    """
    if not numerical_features:
        warnings.warn(
            "No numerical features were supplied.",
            UserWarning,
        )

    if not categorical_features:
        warnings.warn(
            "No categorical features were supplied.",
            UserWarning,
        )

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_pipeline,
                numerical_features,
            ),
            (
                "cat",
                categorical_pipeline,
                categorical_features,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return preprocessor


def build_original_preprocessor() -> ColumnTransformer:
    """
    Build the preprocessor for the original feature set.

    Returns
    -------
    ColumnTransformer
        Unfitted original-feature preprocessor.
    """
    return build_preprocessor(
        numerical_features=ORIGINAL_NUMERICAL_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )


def build_engineered_preprocessor() -> ColumnTransformer:
    """
    Build the preprocessor for the engineered feature set.

    Returns
    -------
    ColumnTransformer
        Unfitted engineered-feature preprocessor.
    """
    engineered_numerical_features = (
        ORIGINAL_NUMERICAL_FEATURES
        + ENGINEERED_NUMERICAL_FEATURES
    )

    return build_preprocessor(
        numerical_features=engineered_numerical_features,
        categorical_features=CATEGORICAL_FEATURES,
    )


# ============================================================
# Processed feature names
# ============================================================

def get_processed_feature_names(
    fitted_preprocessor: ColumnTransformer,
) -> list[str]:
    """
    Retrieve transformed feature names from a fitted preprocessor.

    Parameters
    ----------
    fitted_preprocessor : ColumnTransformer
        Fitted preprocessing transformer.

    Returns
    -------
    list[str]
        Processed numerical and one-hot-encoded feature names.

    Raises
    ------
    ValueError
        If the preprocessor has not been fitted.
    """
    if not hasattr(
        fitted_preprocessor,
        "transformers_",
    ):
        raise ValueError(
            "The preprocessor must be fitted before "
            "processed feature names can be retrieved."
        )

    return (
        fitted_preprocessor
        .get_feature_names_out()
        .tolist()
    )