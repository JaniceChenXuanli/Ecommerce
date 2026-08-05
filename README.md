# E-commerce Customer Lifetime Value Prediction

## Project Overview

This project develops an end-to-end regression workflow for predicting customer lifetime value (CLV) from e-commerce purchasing behaviour.

The solution covers business understanding, exploratory data analysis, feature engineering, preprocessing, baseline modelling, cross-validation, hyperparameter tuning, final model selection, test-set evaluation, residual analysis, model interpretation, artifact saving and deployment considerations.

## Business Objective

Customer Lifetime Value represents the value a customer is expected to generate throughout their relationship with a business.

Reliable CLV estimates can support:

- customer prioritisation;
- retention and reactivation campaigns;
- marketing-budget allocation;
- personalised engagement;
- loyalty programme decisions; and
- long-term profitability planning.

The machine learning task is a **supervised regression problem** because the target, `estimated_lifetime_value`, is continuous.

## Dataset

The project uses `synthetic_data_48.csv`.

### Raw features

| Feature | Description |
|---|---|
| `total_purchase_count` | Total number of purchases made by the customer |
| `average_order_value` | Average value per order |
| `days_since_first_purchase` | Customer tenure in days |
| `days_since_last_purchase` | Customer recency in days |
| `product_category_diversity` | Diversity of purchased product categories |
| `loyalty_program_membership` | Loyalty programme status |
| `estimated_lifetime_value` | Regression target |

### Engineered features

| Feature | Definition |
|---|---|
| `estimated_historical_spend` | `total_purchase_count × average_order_value` |
| `annualised_purchase_frequency` | Purchase count divided by customer tenure in years |
| `recency_ratio` | Days since last purchase divided by days since first purchase |

## Data Quality

The EDA found:

- no missing values;
- no duplicate rows;
- no severe multicollinearity among the original predictors;
- a strongly right-skewed CLV target;
- a small number of unusually high-value customers.

The modular loader in `src/data_loader.py` validates the required schema, numeric types, missing and infinite values, non-negative constraints, loyalty labels, duplicate rows and the logical relationship between recency and tenure.

## Exploratory Findings

The exploratory analysis indicated that:

- higher purchase activity is associated with higher CLV;
- higher average order value is associated with higher CLV;
- longer customer relationships generally correspond with higher CLV in the univariate analysis;
- more recent purchasing activity is associated with higher CLV;
- broader category engagement is positively associated with CLV;
- long-term customers who continue purchasing recently form a particularly valuable segment.

These findings represent associations and should not be interpreted as causal effects.

## Preprocessing and Feature Engineering

The reusable preprocessing pipeline:

1. creates the engineered customer features;
2. imputes missing numerical and categorical values if required;
3. standardises numerical predictors;
4. one-hot encodes loyalty programme membership;
5. preserves preprocessing inside the fitted model pipeline.

The data is divided reproducibly into:

- 60% training;
- 20% validation;
- 20% test;

using `random_state=42`.

The validation set is used for model selection. The untouched test set is used only after the final model has been selected.

## Models Evaluated

Three regression algorithms were evaluated:

- Linear Regression;
- Random Forest Regressor;
- XGBoost Regressor.

Performance was assessed using:

- RMSE;
- MAE;
- R².

Cross-validation and hyperparameter tuning are implemented in `src/model_optimization.py`. Final model selection is based on the lowest held-out validation RMSE.

## Final Model

Linear Regression was selected as the final model because it achieved the strongest validation performance and offered clear interpretability.

### Final test performance

| Metric | Result |
|---|---:|
| RMSE | 77.3894 |
| MAE | 22.5832 |
| R² | 0.9601 |

The model explained approximately 96% of the variation in CLV on the held-out test set.

## Residual and Error Analysis

Residual analysis showed:

- a mean residual of approximately `-9.64`, indicating mild average overprediction;
- a mean absolute residual of approximately `22.58`;
- one unusually large overestimation of approximately `990.46`;
- both overestimation and underestimation among the largest errors.

Customers associated with the ten largest absolute errors had substantially higher purchasing activity than the overall test population, including higher purchase counts, order values, historical spending and annualised purchase frequency.

The model should therefore be used cautiously for exceptionally high-value customers, who may benefit from manual review or specialised modelling.

## Model Interpretation

Because the numerical predictors were standardised, their Linear Regression coefficients represent the expected change in predicted CLV for a one-standard-deviation increase in the corresponding predictor, holding the other predictors constant.

Estimated historical spend was the strongest positive model driver. Product category diversity, average order value, total purchase count and annualised purchase frequency also had positive coefficients.

`days_since_first_purchase` and `recency_ratio` had negative partial coefficients after controlling for the other overlapping purchasing variables. These coefficients describe conditional associations rather than simple standalone relationships.

## Business Recommendations

- Use historical spending together with frequency, order value and recency to identify high-potential customers.
- Encourage repeat purchases through relevant retention and reactivation campaigns.
- Use bundling and personalised recommendations to support average order value and category expansion.
- Treat very high predicted CLV as a prioritisation signal rather than a guaranteed outcome.
- Review unusually high-value customers separately because prediction errors were larger in this segment.
- Validate marketing actions through controlled experiments before inferring causality.

## Limitations

- The dataset is synthetic and may not fully reflect production customer behaviour.
- Linear Regression assumes additive, approximately linear relationships.
- The available predictors focus mainly on purchasing history.
- External factors such as campaigns, seasonality and economic conditions are not included.
- Prediction uncertainty is higher for some extreme high-value customers.
- The target represents an estimated CLV rather than a fully observed long-term outcome.

## Future Improvements

- validate the solution using real transactional data;
- add marketing, browsing, service and demographic features where appropriate;
- evaluate specialised models for high-value customers;
- use prediction intervals or uncertainty estimates;
- monitor data drift and delayed production outcomes;
- retrain the model periodically using recent data;
- compare future model versions against the saved benchmark.

## Deployment Considerations

The final fitted pipeline is saved to:

```text
models/final_linear_regression.pkl
```

The saved object contains both preprocessing and Linear Regression. It can therefore be loaded and used for inference without retraining.

A production workflow should include:

- input schema and value validation;
- consistent feature engineering;
- model and data versioning;
- prediction logging;
- error handling;
- drift monitoring;
- delayed comparison of predicted and realised CLV;
- periodic recalculation of RMSE, MAE and R²;
- controlled model retraining and promotion.

## Repository Structure

```text
Ecommerce_AIAP/
├── config.py
├── main.py
├── eda.ipynb
├── README.md
├── requirements.txt
├── synthetic_data_48.csv
├── models/
│   └── final_linear_regression.pkl
├── results/
│   ├── benchmark_results.csv
│   ├── best_parameters.csv
│   ├── business_recommendations.csv
│   ├── final_model_comparison.csv
│   ├── final_test_metrics.csv
│   ├── final_test_predictions.csv
│   ├── future_improvements.csv
│   ├── linear_regression_coefficients.csv
│   ├── linear_regression_tuning_summary.csv
│   ├── project_limitations.csv
│   ├── random_forest_tuning_summary.csv
│   ├── selected_model_summary.csv
│   └── xgboost_tuning_summary.csv
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── feature_engineering.py
    ├── preprocessing.py
    ├── models.py
    └── model_optimization.py
```

## Running the Project

Create and activate your Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

Run the complete modelling workflow from the repository root:

```bash
python main.py
```

The script will:

1. load and validate the dataset;
2. create the engineered features;
3. perform the train-validation-test split;
4. train the candidate baseline models;
5. select the model with the lowest validation RMSE;
6. evaluate the selected model on the test set;
7. save the model, comparison table, test metrics and predictions.

## Configuration

Project settings are centralised in `config.py`, including:

- dataset path;
- target column;
- split proportions;
- random seed;
- required schema;
- model and results directories;
- final model filename.

This avoids duplicating hard-coded values across project files.

## Reproducibility Notes

- The same `random_state=42` is used for reproducible splitting and model initialisation.
- Preprocessing is fitted only on training data through scikit-learn pipelines.
- Validation data is reserved for model selection.
- Test data is held out until final evaluation.
- The fitted pipeline is serialised using `joblib`.
- Final metrics and row-level predictions are saved separately for traceability.

## Author

Janice Tan  
AIAP Capstone Project
