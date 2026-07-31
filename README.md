# E-commerce Customer Lifetime Value Prediction

Exploratory Data Analysis of customer purchasing behaviour to understand the key drivers of Customer Lifetime Value (CLV).

## Workflow

Business Understanding
        ↓
Data Quality Assessment
        ↓
Target Variable Analysis
        ↓
Numerical Feature Analysis
        ↓
Categorical Feature Analysis
        ↓
Feature vs Target Analysis
        ↓
Correlation Analysis
        ↓
Multivariate Analysis
        ↓
EDA Summary
        ↓
Model Development




## Project Overview

This project explores an e-commerce customer dataset to understand the behavioural factors associated with Customer Lifetime Value (CLV).

The objective of this exploratory data analysis (EDA) is to identify important data characteristics, evaluate data quality, uncover relationships between customer behaviour and CLV, and provide recommendations for feature engineering and predictive modelling.

The findings from this analysis will support the development of a machine learning regression model for Customer Lifetime Value prediction.

---

## Business Problem

Customer Lifetime Value (CLV) represents the total value a customer is expected to generate throughout their relationship with a business.

Accurately estimating CLV allows organisations to:

- Identify high-value customers
- Improve customer retention strategies
- Optimise marketing investment
- Personalise customer engagement
- Increase long-term profitability

---

## Dataset

The dataset contains customer purchasing behaviour together with an estimated Customer Lifetime Value.

### Features

| Feature | Description |
|---------|-------------|
| total_purchase_count | Total number of purchases made by the customer |
| average_order_value | Average value per order |
| days_since_first_purchase | Customer tenure |
| days_since_last_purchase | Customer recency |
| product_category_diversity | Diversity of purchased product categories |
| loyalty_program_membership | Loyalty programme membership status |
| estimated_lifetime_value | Target variable |

---

## Exploratory Data Analysis

The notebook includes:

- Data quality assessment
- Missing value analysis
- Duplicate analysis
- Summary statistics
- Target variable analysis
- Numerical feature analysis
- Categorical feature analysis
- Feature vs target analysis
- Correlation analysis
- Multivariate analysis
- EDA summary and modelling recommendations

---

## Key Findings

The exploratory analysis identified several important business insights:

- The dataset contains no missing values or duplicate records.
- Customer Lifetime Value is highly right-skewed, with a small number of customers contributing disproportionately high value.
- Purchase Frequency demonstrates the strongest positive relationship with Customer Lifetime Value.
- Customers with higher Average Order Value generally exhibit higher Customer Lifetime Value.
- Longer customer tenure is associated with higher Customer Lifetime Value.
- More recent purchasing activity is associated with higher Customer Lifetime Value.
- Greater product category diversity is positively associated with Customer Lifetime Value.
- No severe multicollinearity was observed among the predictor variables.
- Long-term customers who continue purchasing recently represent the highest-value customer segment.

---

## Modelling Recommendations

Based on the EDA findings:

- Retain all numerical variables.
- One-hot encode the loyalty programme membership feature.
- Standardise numerical features for linear models.
- Use train, validation and test datasets.
- Begin with Linear Regression as the baseline model.
- Compare performance against Random Forest and XGBoost.
- Evaluate using RMSE, MAE and R².

---

## Repository Structure

```
.
├── README.md
├── eda.ipynb
└── requirements.txt
```

---

## Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
```

---


## Preprocessing Pipeline

The preprocessing workflow has been modularised into `src/preprocessing.py`.

The module provides reusable preprocessing functions for model development, including:

- prevention of target leakage;
- optional customer feature engineering;
- consistent train-validation-test splitting;
- missing-value imputation;
- numerical feature scaling using StandardScaler;
- categorical feature encoding using OneHotEncoder;
- validation of feature assignments; and
- retrieval of processed feature names for model interpretation.


## Final Model Selection

Three regression models were evaluated.

• Linear Regression
• Random Forest
• XGBoost

Model selection was based on validation RMSE.

The selected model was subsequently evaluated on the untouched test dataset.






## Author

Janice Tan

AIAP Technical Assessment