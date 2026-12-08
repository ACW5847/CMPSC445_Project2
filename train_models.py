
"""
File: train_models.py
Course: CMPSC 445
Project: Income Inequality Across US Counties

Description:
Trains and compares regression models to predict county-level
income inequality using the Gini coefficient.

Models:
1. Linear Regression
2. Ridge Regression
3. Random Forest Regressor
4. Gradient Boosting Regressor

Evaluation:
MAE, RMSE, R2, and permutation feature importance.
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_FILE = Path("data/processed/counties_2024.csv")
OUTPUT_DIR = Path("results/ml")
FIGURES_DIR = OUTPUT_DIR / "figures"

TARGET = "gini"

FEATURES = [
    "median_household_income",
    "log_population",
    "median_age",
    "per_capita_income",
    "median_home_value",
    "median_rent",
    "average_household_size",
    "poverty_rate",
    "unemployment_rate",
    "labor_participation_rate",
    "bachelors_or_higher_rate",
    "graduate_degree_rate",
    "homeownership_rate",
    "home_price_to_income",
    "rent_to_income"
]

TEST_SIZE = 0.20
RANDOM_STATE = 42


# --------------------------------------------------
# CREATE OUTPUT DIRECTORIES
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

print("=" * 65)
print("COUNTY INCOME INEQUALITY - MACHINE LEARNING")
print("=" * 65)

print("\n1. LOADING DATA")

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)

required_columns = FEATURES + [TARGET]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

if df[required_columns].isna().any().any():
    raise ValueError("Dataset contains missing model values.")

if not np.isfinite(df[required_columns].to_numpy(dtype=float)).all():
    raise ValueError("Dataset contains infinite or non-numeric values.")

if not df[TARGET].between(0, 1).all():
    raise ValueError("Gini values must be between 0 and 1.")

X = df[FEATURES]
y = df[TARGET]

print(f"Total counties: {len(df)}")
print(f"Number of features: {len(FEATURES)}")
print(f"Target variable: {TARGET}")
print(f"Scikit-learn version: {sklearn.__version__}")


# --------------------------------------------------
# TRAIN / TEST SPLIT
# --------------------------------------------------

print("\n2. SPLITTING DATA")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

print(f"Training counties: {len(X_train)}")
print(f"Testing counties: {len(X_test)}")


# --------------------------------------------------
# DEFINE MODELS
# --------------------------------------------------

print("\n3. DEFINING MODELS")

models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),

    "Random Forest": RandomForestRegressor(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=3,
        loss="squared_error",
        random_state=RANDOM_STATE
    )
}

for name in models:
    print(f"- {name}")


# --------------------------------------------------
# TRAIN AND EVALUATE MODELS
# --------------------------------------------------

print("\n4. TRAINING AND EVALUATING MODELS")

evaluation_results = []
trained_models = {}
predictions = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    trained_models[name] = model
    predictions[name] = y_pred

    evaluation_results.append({
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"MAE:  {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2:   {r2:.6f}")


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

print("\n5. MODEL COMPARISON")

results_df = pd.DataFrame(evaluation_results)
results_df = results_df.sort_values("RMSE").reset_index(drop=True)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\nMODEL PERFORMANCE")
print("-" * 65)
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

best_model_name = results_df.iloc[0]["model"]
best_model = trained_models[best_model_name]
best_predictions = predictions[best_model_name]

print("\nBEST MODEL")
print("-" * 65)
print(f"Selected model: {best_model_name}")
print(f"Test RMSE: {results_df.iloc[0]['RMSE']:.6f}")
print(f"Test MAE:  {results_df.iloc[0]['MAE']:.6f}")
print(f"Test R2:   {results_df.iloc[0]['R2']:.6f}")


# --------------------------------------------------
# SAVE BEST MODEL
# --------------------------------------------------

print("\n6. SAVING BEST MODEL")

joblib.dump(
    best_model,
    OUTPUT_DIR / "best_model.pkl"
)

metadata = {
    "model_name": best_model_name,
    "target": TARGET,
    "features": FEATURES,
    "test_size": TEST_SIZE,
    "random_state": RANDOM_STATE,
    "training_rows": len(X_train),
    "testing_rows": len(X_test),
    "sklearn_version": sklearn.__version__
}

with open(OUTPUT_DIR / "model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

print(f"Saved: {OUTPUT_DIR / 'best_model.pkl'}")
print(f"Saved: {OUTPUT_DIR / 'model_metadata.json'}")


# --------------------------------------------------
# COUNTY-LEVEL PREDICTIONS
# --------------------------------------------------

print("\n7. SAVING COUNTY PREDICTIONS")

prediction_df = pd.DataFrame({
    "county_name": df.loc[X_test.index, "county_name"].values,
    "fips": df.loc[X_test.index, "fips"].values,
    "actual_gini": y_test.values,
    "predicted_gini": best_predictions,
})

prediction_df["residual"] = (
    prediction_df["actual_gini"] -
    prediction_df["predicted_gini"]
)

prediction_df.to_csv(
    OUTPUT_DIR / "county_predictions.csv",
    index=False
)

print(f"Saved {len(prediction_df)} county predictions.")


# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

print("\n8. CALCULATING FEATURE IMPORTANCE")

importance = permutation_importance(
    best_model,
    X_test,
    y_test,
    n_repeats=15,
    random_state=RANDOM_STATE,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std
})

importance_df = importance_df.sort_values(
    "importance_mean",
    ascending=False
).reset_index(drop=True)

importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

print("\nFEATURE IMPORTANCE RANKING")
print("-" * 65)
print(importance_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


# --------------------------------------------------
# VISUALIZATION 1: MODEL COMPARISON
# --------------------------------------------------

print("\n9. GENERATING VISUALIZATIONS")

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

metrics = ["MAE", "RMSE", "R2"]
titles = ["Mean Absolute Error", "Root Mean Squared Error", "R-squared"]

for ax, metric, title in zip(axes, metrics, titles):

    ordered = results_df.sort_values(metric, ascending=(metric != "R2"))

    bars = ax.bar(
        ordered["model"],
        ordered[metric]
    )

    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=35)

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=8
        )

fig.suptitle("Regression Model Performance Comparison")
fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# VISUALIZATION 2: FEATURE IMPORTANCE
# --------------------------------------------------

top_features = importance_df.head(15).sort_values(
    "importance_mean"
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    top_features["feature"],
    top_features["importance_mean"],
    xerr=top_features["importance_std"],
    capsize=3
)

ax.set_title(f"Feature Importance - {best_model_name}")
ax.set_xlabel("Decrease in model performance when feature is shuffled")
ax.set_ylabel("Socioeconomic Feature")
ax.axvline(0, linewidth=0.8)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# VISUALIZATION 3: ACTUAL VS PREDICTED GINI
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 7))

ax.scatter(
    y_test,
    best_predictions,
    alpha=0.6
)

minimum = min(y_test.min(), best_predictions.min())
maximum = max(y_test.max(), best_predictions.max())

ax.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

ax.set_title(f"Actual vs Predicted Gini - {best_model_name}")
ax.set_xlabel("Actual Gini Coefficient")
ax.set_ylabel("Predicted Gini Coefficient")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# COMPLETION SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("MACHINE LEARNING PIPELINE COMPLETED")
print("=" * 65)

print(f"Best model: {best_model_name}")
print(f"MAE:  {results_df.iloc[0]['MAE']:.6f}")
print(f"RMSE: {results_df.iloc[0]['RMSE']:.6f}")
print(f"R2:   {results_df.iloc[0]['R2']:.6f}")

print("\nOUTPUT DIRECTORY")
print(OUTPUT_DIR)

print("\nGENERATED FILES")
for path in sorted(OUTPUT_DIR.rglob("*")):
    if path.is_file():
        print(f"- {path}")

print("\nAll models trained and results saved successfully.")
