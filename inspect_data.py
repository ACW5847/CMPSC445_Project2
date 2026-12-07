"""
File: inspect_data.py
Author: Anthony Wert
Course: CMPSC 445
Project: Income Inequality Across US Counties

Description:
Inspects raw Census data for invalid values, duplicates, and statistical patterns.
"""

import pandas as pd

FILE = "data/raw/counties_2024.csv"

df = pd.read_csv(FILE, dtype={
    "fips": str,
    "state": str,
    "county": str
})

numeric = df.select_dtypes(include="number")

# General dataset information
print("DATASET INFORMATION")
print("-" * 60)
print(f"Total rows: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"Duplicate rows: {df.duplicated().sum()}")
print(f"Duplicate FIPS codes: {df['fips'].duplicated().sum()}")
print(f"States and DC: {df['state'].nunique()}")

# Inspect columns for missing or invalid values
print("\nDATA QUALITY")
print("-" * 60)

quality = pd.DataFrame({
    "missing": df.isna().sum(),
    "negative": (numeric < 0).sum(),
    "zero": (numeric == 0).sum()
}).fillna(0).astype(int)

print(quality.to_string())

# Inspect numeric distributions
print("\nNUMERIC STATISTICS")
print("-" * 60)

print(numeric.describe().T.round(4).to_string())

# Validate target variable
print("\nTARGET VALIDATION")
print("-" * 60)

invalid_gini = df[
    (df["gini"] < 0) |
    (df["gini"] > 1) |
    (df["gini"].isna())
]

print(f"Invalid Gini values: {len(invalid_gini)}")

# Counties with highest inequality
print("\nTOP 10 COUNTIES BY INEQUALITY")
print("-" * 60)

columns = [
    "county_name",
    "gini",
    "gini_moe",
    "population",
    "median_household_income"
]

print(df.nlargest(10, "gini")[columns].to_string(index=False))

# Counties with lowest inequality
print("\nBOTTOM 10 COUNTIES BY INEQUALITY")
print("-" * 60)

print(df.nsmallest(10, "gini")[columns].to_string(index=False))

# Inspect target uncertainty
print("\nGINI MARGIN OF ERROR")
print("-" * 60)

valid_moe = df.loc[df["gini_moe"] >= 0, "gini_moe"]

print(valid_moe.describe())
print(f"Counties with MOE above 0.05: {(valid_moe > 0.05).sum()}")
print(f"Counties with MOE above 0.10: {(valid_moe > 0.10).sum()}")

# Inspect correlations
print("\nCORRELATIONS WITH GINI")
print("-" * 60)

# Exclude negative Census placeholder values
valid_numeric = numeric.mask(numeric < 0)

correlations = valid_numeric.corr()["gini"]
print(correlations.sort_values(ascending=False).round(4))
