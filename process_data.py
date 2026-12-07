"""
File: process_data.py
Author: Anthony Wert
Course: CMPSC 445
Project: Income Inequality Across US Counties

Description:
Cleans, transforms, and validates Census data for machine learning.
"""

import pandas as pd
import numpy as np
from pathlib import Path

INPUT_FILE = Path("data/raw/counties_2024.csv")
OUTPUT_FILE = Path("data/processed/counties_2024.csv")

df = pd.read_csv(INPUT_FILE, dtype={
    "fips": str,
    "state": str,
    "county": str
})

original_rows = len(df)

print("DATA CLEANING")
print("-" * 60)

# Replace invalid Census placeholder values
numeric_columns = df.select_dtypes(include="number").columns

invalid_count = (df[numeric_columns] < 0).sum().sum()

df[numeric_columns] = df[numeric_columns].mask(
    df[numeric_columns] < 0
)

print(f"Invalid values replaced: {invalid_count}")

# Remove duplicate counties
duplicates = df["fips"].duplicated().sum()
df = df.drop_duplicates(subset="fips")

print(f"Duplicate counties removed: {duplicates}")

# Remove observations with missing values
missing_rows = df.isna().any(axis=1)

print("\nCounties containing missing values:")
print(df.loc[missing_rows, ["county_name", "fips"]].to_string(
    index=False
))

df = df.dropna().copy()

# Validate the target variable
df = df[df["gini"].between(0, 1)].copy()

print(f"\nOriginal rows: {original_rows}")
print(f"Rows after cleaning: {len(df)}")
print(f"Rows removed: {original_rows - len(df)}")

# Feature engineering
print("\nFEATURE ENGINEERING")
print("-" * 60)


def safe_divide(numerator, denominator):
    return numerator / denominator.replace(0, np.nan)


# Poverty rate
df["poverty_rate"] = safe_divide(
    df["below_poverty"],
    df["poverty_population"]
) * 100

# Unemployment rate
df["unemployment_rate"] = safe_divide(
    df["unemployed"],
    df["civilian_labor_force"]
) * 100

# Labor force participation rate
df["labor_participation_rate"] = safe_divide(
    df["labor_force"],
    df["working_age_population"]
) * 100

# Population with a bachelor's degree or higher
df["bachelors_or_higher_rate"] = safe_divide(
    df["bachelors"] +
    df["masters"] +
    df["professional_degree"] +
    df["doctorate"],
    df["education_population"]
) * 100

# Population with a graduate or professional degree
df["graduate_degree_rate"] = safe_divide(
    df["masters"] +
    df["professional_degree"] +
    df["doctorate"],
    df["education_population"]
) * 100

# Homeownership rate
df["homeownership_rate"] = safe_divide(
    df["owner_occupied"],
    df["occupied_housing"]
) * 100

# Home value relative to household income
df["home_price_to_income"] = safe_divide(
    df["median_home_value"],
    df["median_household_income"]
)

# Annual rent relative to household income
df["rent_to_income"] = safe_divide(
    df["median_rent"] * 12,
    df["median_household_income"]
) * 100

# Log transformation of population
df["log_population"] = np.log1p(df["population"])

# Identify model inputs and metadata
features = [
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

metadata = [
    "county_name",
    "fips",
    "state",
    "county",
    "year",
    "population",
    "gini_moe"
]

target = "gini"

# Construct the final dataset
processed = df[metadata + features + [target]].copy()

# Remove undefined or infinite values
processed = processed.replace([np.inf, -np.inf], np.nan)
processed = processed.dropna()

# Validate percentage-based features
percentage_features = [
    "poverty_rate",
    "unemployment_rate",
    "labor_participation_rate",
    "bachelors_or_higher_rate",
    "graduate_degree_rate",
    "homeownership_rate"
]

for column in percentage_features:
    invalid = ~processed[column].between(0, 100)

    if invalid.any():
        print(f"Invalid {column}: {invalid.sum()}")
        processed = processed.loc[~invalid].copy()

# Round numeric values
processed[features] = processed[features].round(6)

# Save the processed dataset
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
processed.to_csv(OUTPUT_FILE, index=False)

# Final dataset information
print("\nFINAL DATASET")
print("-" * 60)

print(f"Original rows: {original_rows}")
print(f"Final rows: {len(processed)}")
print(f"Total rows removed: {original_rows - len(processed)}")
print(f"Data retained: {len(processed) / original_rows * 100:.2f}%")
print(f"Total columns: {len(processed.columns)}")
print(f"Model features: {len(features)}")
print(f"Metadata columns: {len(metadata)}")
print(f"Target variables: 1")
print(f"Missing values: {processed.isna().sum().sum()}")
print(f"Duplicate FIPS codes: {processed['fips'].duplicated().sum()}")
print(f"States and DC: {processed['state'].nunique()}")

# Display feature statistics
print("\nFEATURE STATISTICS")
print("-" * 60)

print(processed[features].describe().T.round(4).to_string())

# Display correlations with the target
print("\nFEATURE CORRELATIONS WITH GINI")
print("-" * 60)

correlations = processed[features + [target]].corr()[target]
correlations = correlations.drop(target)

print(correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
).round(4))

print(f"\nDataset saved to: {OUTPUT_FILE}")
