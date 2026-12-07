"""
File: historical_analysis.py
Author: Anthony Wert
Course: CMPSC 445
Project: Income Inequality Across US Counties

Description:
Collects and analyzes historical changes in county-level income inequality.
"""

import os
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

API_KEY = os.getenv("CENSUS_API_KEY")

YEARS = [2014, 2019, 2024]

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
FIGURE_DIR = Path("results/figures")

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

VARIABLES = {
    "NAME": "county_name",
    "B19083_001E": "gini",
    "B19083_001M": "gini_moe",
    "B01003_001E": "population"
}


def collect_historical(year):
    file = RAW_DIR / f"historical_{year}.csv"

    if file.exists():
        print(f"Loading existing {year} data...")
        return pd.read_csv(file, dtype={
            "state": str,
            "county": str,
            "fips": str
        })

    if not API_KEY:
        raise ValueError("Census API key is missing.")

    print(f"Collecting {year} historical data...")

    url = f"https://api.census.gov/data/{year}/acs/acs5"

    params = {
        "get": ",".join(VARIABLES.keys()),
        "for": "county:*",
        "in": "state:*",
        "key": API_KEY
    }

    response = requests.get(url, params=params, timeout=60)

    if response.status_code != 200:
        raise RuntimeError(
            f"Census API returned status {response.status_code}"
        )

    data = response.json()

    df = pd.DataFrame(data[1:], columns=data[0])
    df = df.rename(columns=VARIABLES)

    df = df[df["state"].astype(int) < 60].copy()

    df["fips"] = df["state"] + df["county"]
    df["year"] = year

    for column in ["gini", "gini_moe", "population"]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df.to_csv(file, index=False)

    return df


# Collect and clean historical data
datasets = []

for year in YEARS:

    if year == 2024:
        df = pd.read_csv(
            RAW_DIR / "counties_2024.csv",
            dtype={
                "fips": str,
                "state": str,
                "county": str
            }
        )
    else:
        df = collect_historical(year)

    df = df[[
        "county_name", "fips", "state", "county",
        "year", "gini", "gini_moe", "population"
    ]].copy()

    original_rows = len(df)

    df = df.drop_duplicates(subset="fips")
    df = df.dropna()

    df = df[
        df["gini"].between(0, 1) &
        df["gini_moe"].between(0, 1) &
        (df["population"] > 0)
    ].copy()

    print(f"\nYEAR: {year}")
    print(f"Original counties: {original_rows}")
    print(f"Valid counties: {len(df)}")
    print(f"Removed counties: {original_rows - len(df)}")

    datasets.append(df)


historical = pd.concat(datasets, ignore_index=True)

historical.to_csv(
    PROCESSED_DIR / "historical_inequality.csv",
    index=False
)

print("\nCOMBINED HISTORICAL DATASET")
print("-" * 60)
print(f"Total observations: {len(historical)}")
print(f"Unique county FIPS codes: {historical['fips'].nunique()}")
print(f"Missing values: {historical.isna().sum().sum()}")
print(f"Duplicate county-year records: "
      f"{historical.duplicated(['fips', 'year']).sum()}")


# Match counties present in all three periods
# Exclude changed names or identifiers
matches = historical.groupby("fips").agg(
    years=("year", "nunique"),
    names=("county_name", "nunique")
)

valid_fips = matches[
    (matches["years"] == len(YEARS)) &
    (matches["names"] == 1)
].index

matched = historical[
    historical["fips"].isin(valid_fips)
].copy()

print("\nMATCHED COUNTY DATASET")
print("-" * 60)
print(f"Matched counties: {len(valid_fips)}")
print(f"Matched observations: {len(matched)}")

matched.to_csv(
    PROCESSED_DIR / "historical_matched.csv",
    index=False
)


# Calculate historical summary statistics
summary = matched.groupby("year").agg(
    counties=("gini", "count"),
    mean_gini=("gini", "mean"),
    median_gini=("gini", "median"),
    std_gini=("gini", "std"),
    min_gini=("gini", "min"),
    max_gini=("gini", "max"),
    mean_moe=("gini_moe", "mean")
)

print("\nHISTORICAL SUMMARY")
print("-" * 60)
print(summary.round(4).to_string())

summary.to_csv(PROCESSED_DIR / "historical_summary.csv")


# Calculate changes for individual counties
changes = matched.pivot(
    index=["fips", "county_name"],
    columns="year",
    values="gini"
).reset_index()

changes.columns = [
    "fips", "county_name",
    "gini_2014", "gini_2019", "gini_2024"
]

changes["change_2014_2019"] = (
    changes["gini_2019"] - changes["gini_2014"]
)

changes["change_2019_2024"] = (
    changes["gini_2024"] - changes["gini_2019"]
)

changes["change_2014_2024"] = (
    changes["gini_2024"] - changes["gini_2014"]
)

# Compare changes against approximate combined margins of error
moe = matched.pivot(
    index="fips",
    columns="year",
    values="gini_moe"
)

combined_moe = (
    moe[2014] ** 2 + moe[2024] ** 2
) ** 0.5

changes["change_moe"] = changes["fips"].map(combined_moe)

changes["change_exceeds_moe"] = (
    changes["change_2014_2024"].abs() >
    changes["change_moe"]
)

changes.to_csv(
    PROCESSED_DIR / "county_inequality_changes.csv",
    index=False
)

increased = (changes["change_2014_2024"] > 0).sum()
decreased = (changes["change_2014_2024"] < 0).sum()
unchanged = (changes["change_2014_2024"] == 0).sum()

print("\nINEQUALITY CHANGES: 2014-2024")
print("-" * 60)
print(f"Counties with increased inequality: {increased}")
print(f"Counties with decreased inequality: {decreased}")
print(f"Counties with unchanged inequality: {unchanged}")

print(f"Mean Gini change: "
      f"{changes['change_2014_2024'].mean():.4f}")

print(f"Changes exceeding combined MOE: "
      f"{changes['change_exceeds_moe'].sum()}")

columns = [
    "county_name",
    "gini_2014",
    "gini_2024",
    "change_2014_2024",
    "change_exceeds_moe"
]

print("\nLARGEST INCREASES IN INEQUALITY")
print(changes.nlargest(
    10, "change_2014_2024"
)[columns].to_string(index=False))

print("\nLARGEST DECREASES IN INEQUALITY")
print(changes.nsmallest(
    10, "change_2014_2024"
)[columns].to_string(index=False))


# Generate historical visualizations
sns.set_theme(style="whitegrid")


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=300)
    plt.close()
    print(f"Saved: {filename}")


# Average county inequality over time
plt.figure(figsize=(10, 6))

plt.plot(
    summary.index,
    summary["mean_gini"],
    marker="o",
    label="Mean"
)

plt.plot(
    summary.index,
    summary["median_gini"],
    marker="s",
    label="Median"
)

plt.xticks(YEARS)
plt.title("County Income Inequality Over Time")
plt.xlabel("ACS Release Year")
plt.ylabel("Gini Coefficient")
plt.legend()

save_figure("historical_gini_trend.png")


# Compare historical distributions
plt.figure(figsize=(10, 6))

sns.boxplot(
    data=matched,
    x="year",
    y="gini"
)

plt.title("Distribution of County Inequality Over Time")
plt.xlabel("ACS Release Year")
plt.ylabel("Gini Coefficient")

save_figure("historical_gini_distribution.png")


# Distribution of county changes
plt.figure(figsize=(10, 6))

sns.histplot(
    changes["change_2014_2024"],
    bins=40,
    kde=True
)

plt.axvline(
    0,
    color="red",
    linestyle="--"
)

plt.title("Changes in County Income Inequality: 2014-2024")
plt.xlabel("Change in Gini Coefficient")
plt.ylabel("Number of Counties")

save_figure("historical_gini_changes.png")


# Counties with largest estimated changes
extremes = pd.concat([
    changes.nsmallest(10, "change_2014_2024"),
    changes.nlargest(10, "change_2014_2024")
])

extremes = extremes.sort_values("change_2014_2024")

plt.figure(figsize=(12, 10))

colors = [
    "indianred" if value > 0 else "steelblue"
    for value in extremes["change_2014_2024"]
]

plt.barh(
    extremes["county_name"],
    extremes["change_2014_2024"],
    color=colors
)

plt.axvline(0, color="black", linewidth=0.8)

plt.title("Largest Estimated Changes in County Inequality")
plt.xlabel("Gini Change: 2014-2024")

save_figure("historical_largest_changes.png")

print("\nHistorical analysis complete.")
