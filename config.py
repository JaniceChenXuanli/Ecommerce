"""Central configuration for the E-commerce CLV project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Data
DATA_PATH = PROJECT_ROOT / "synthetic_data_48.csv"
TARGET_COLUMN = "estimated_lifetime_value"

# Reproducible train / validation / test split: 60% / 20% / 20%
VALIDATION_SIZE = 0.20
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Model selection
SELECTION_METRIC = "Validation RMSE"

# Output locations
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FINAL_MODEL_FILENAME = "final_linear_regression.pkl"

# Expected raw dataset schema
NUMERICAL_COLUMNS = [
    "total_purchase_count",
    "average_order_value",
    "days_since_first_purchase",
    "days_since_last_purchase",
    "product_category_diversity",
]

CATEGORICAL_COLUMNS = [
    "loyalty_program_membership",
]

REQUIRED_COLUMNS = (
    NUMERICAL_COLUMNS
    + CATEGORICAL_COLUMNS
    + [TARGET_COLUMN]
)

ALLOWED_LOYALTY_VALUES = {
    "Member",
    "Non-Member",
}
