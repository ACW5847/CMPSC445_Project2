# Machine Learning Results

## Overview

This module predicts county-level income inequality using the Gini coefficient as the target variable.

The dataset contains 3,133 U.S. counties and 15 socioeconomic input features. The models were trained using `data/processed/counties_2024.csv`.

## Models Evaluated

Four regression models were trained and compared:
- Linear Regression
- Ridge Regression
- Random Forest
- Gradient Boosting

The dataset was divided into 80% training data and 20% testing data using a random state of 42.

## Model Performance

Models were evaluated using MAE, RMSE, and R-squared (R²).

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.013641 | 0.018809 | 0.701765 |
| Ridge Regression | 0.013645 | 0.018810 | 0.701711 |
| Gradient Boosting | 0.015100 | 0.020868 | 0.632862 |
| Random Forest | 0.015570 | 0.022085 | 0.588818 |

Linear Regression achieved the lowest RMSE and was selected as the best-performing model.

Its R² score of approximately 0.702 indicates that it explains about 70.2% of the variation in Gini coefficients within the test dataset.

## Feature Importance

Permutation importance was used to evaluate how much each feature contributed to predictive performance.

The five most influential features were:
1. Per Capita Income
2. Median Household Income
3. Poverty Rate
4. Labor Participation Rate
5. Average Household Size

Feature importance represents predictive association and does not establish causation.

## Generated Files

- `best_model.pkl` - Saved Linear Regression model.
- `model_metadata.json` - Model configuration and feature information.
- `model_comparison.csv` - Performance metrics for all four models.
- `feature_importance.csv` - Permutation importance results.
- `county_predictions.csv` - Actual and predicted Gini coefficients for test counties.
- `figures/model_comparison.png` - Model performance comparison.
- `figures/feature_importance.png` - Feature importance visualization.
- `figures/actual_vs_predicted.png` - Actual versus predicted Gini coefficients.

## Reproducing the Results

From the project root directory, install dependencies and run:

```bash
pip install -r requirements.txt
python train_models.py
```