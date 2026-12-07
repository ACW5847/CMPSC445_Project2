"""
File: exploratory_analysis.py
Author: Anthony Wert
Course: CMPSC 445
Project: Income Inequality Across US Counties

Description:
Analyzes socioeconomic relationships and generates statistical visualizations.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

INPUT_FILE = Path("data/processed/counties_2024.csv")
OUTPUT_DIR = Path("results/figures")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE, dtype={
    "fips": str,
    "state": str,
    "county": str
})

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

sns.set_theme(style="whitegrid")


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()
    print(f"Saved: {filename}")


# 1. Distribution of Gini coefficients
plt.figure(figsize=(10, 6))

sns.histplot(df["gini"], bins=40, kde=True)

plt.axvline(
    df["gini"].mean(),
    color="red",
    linestyle="--",
    label="Mean"
)

plt.title("Distribution of County Income Inequality")
plt.xlabel("Gini Coefficient")
plt.ylabel("Number of Counties")
plt.legend()

save_figure("gini_distribution.png")


# 2. Feature correlation heatmap
correlation = df[features + ["gini"]].corr()

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Socioeconomic Feature Correlation Matrix")

save_figure("correlation_heatmap.png")


# 3. Correlations with Gini
target_corr = correlation["gini"].drop("gini")
target_corr = target_corr.sort_values()

plt.figure(figsize=(10, 8))

colors = [
    "steelblue" if value >= 0 else "indianred"
    for value in target_corr
]

plt.barh(target_corr.index, target_corr, color=colors)
plt.axvline(0, color="black", linewidth=0.8)

plt.title("Feature Correlations with Income Inequality")
plt.xlabel("Pearson Correlation Coefficient")

save_figure("gini_correlations.png")


# 4. Poverty rate versus inequality
plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x="poverty_rate",
    y="gini",
    scatter_kws={"alpha": 0.3, "s": 15},
    line_kws={"color": "red"}
)

plt.title("Poverty Rate vs. Income Inequality")
plt.xlabel("Poverty Rate (%)")
plt.ylabel("Gini Coefficient")

save_figure("poverty_vs_gini.png")


# 5. Income versus inequality
plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x="median_household_income",
    y="gini",
    scatter_kws={"alpha": 0.3, "s": 15},
    line_kws={"color": "red"}
)

plt.title("Median Household Income vs. Income Inequality")
plt.xlabel("Median Household Income ($)")
plt.ylabel("Gini Coefficient")

save_figure("income_vs_gini.png")


# 6. Homeownership versus inequality
plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x="homeownership_rate",
    y="gini",
    scatter_kws={"alpha": 0.3, "s": 15},
    line_kws={"color": "red"}
)

plt.title("Homeownership Rate vs. Income Inequality")
plt.xlabel("Homeownership Rate (%)")
plt.ylabel("Gini Coefficient")

save_figure("homeownership_vs_gini.png")


# 7. Rental affordability versus inequality
plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x="rent_to_income",
    y="gini",
    scatter_kws={"alpha": 0.3, "s": 15},
    line_kws={"color": "red"}
)

plt.title("Rent-to-Income Ratio vs. Income Inequality")
plt.xlabel("Rent-to-Income Proxy (%)")
plt.ylabel("Gini Coefficient")

save_figure("rent_to_income_vs_gini.png")


# 8. Population versus Gini uncertainty
plt.figure(figsize=(10, 6))

plt.scatter(
    df["population"],
    df["gini_moe"],
    alpha=0.3,
    s=15
)

plt.xscale("log")
plt.title("County Population vs. Gini Margin of Error")
plt.xlabel("Population (Log Scale)")
plt.ylabel("Gini Margin of Error")

save_figure("population_vs_gini_moe.png")


# 9. Average county inequality by state
df["state_name"] = df["county_name"].str.rsplit(
    ", ", n=1
).str[-1]

state_gini = df.groupby("state_name")["gini"].mean()
state_gini = state_gini.sort_values()

plt.figure(figsize=(12, 14))

state_gini.plot(kind="barh", color="steelblue")

plt.axvline(
    df["gini"].mean(),
    color="red",
    linestyle="--",
    label="National County Mean"
)

plt.title("Average County Income Inequality by State")
plt.xlabel("Mean County Gini Coefficient")
plt.ylabel("State")
plt.legend()

save_figure("state_average_gini.png")


# 10. Inequality by population group
df["population_group"] = pd.qcut(
    df["population"],
    q=4,
    labels=["Small", "Medium", "Large", "Very Large"]
)

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="population_group",
    y="gini"
)

plt.title("Income Inequality by County Population Group")
plt.xlabel("Population Quartile")
plt.ylabel("Gini Coefficient")

save_figure("inequality_by_population.png")


# Identify highly correlated feature pairs
print("\nHIGHLY CORRELATED FEATURE PAIRS")
print("-" * 60)

feature_corr = df[features].corr()

for i in range(len(features)):
    for j in range(i + 1, len(features)):
        value = feature_corr.iloc[i, j]

        if abs(value) >= 0.80:
            print(
                f"{features[i]} / "
                f"{features[j]}: {value:.4f}"
            )


# Compare Gini uncertainty with county population
print("\nPOPULATION AND GINI UNCERTAINTY")
print("-" * 60)

print(df.groupby(
    "population_group",
    observed=True
).agg(
    counties=("gini", "count"),
    mean_population=("population", "mean"),
    mean_gini=("gini", "mean"),
    mean_gini_moe=("gini_moe", "mean")
).round(4).to_string())


# Summarize state-level results
print("\nHIGHEST AVERAGE COUNTY GINI")
print(state_gini.tail(10).sort_values(
    ascending=False
).round(4))

print("\nLOWEST AVERAGE COUNTY GINI")
print(state_gini.head(10).round(4))

print("\nExploratory analysis complete.")
print(f"Figures saved to: {OUTPUT_DIR}")
