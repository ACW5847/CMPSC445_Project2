"""
File: collect_data.py
Author: Anthony Wert
Course: CMPSC 445
Project: Income Inequality Across US Counties

Description:
Collects county-level socioeconomic data from the US Census ACS API
"""

import os
import requests
import pandas as pd
from pathlib import Path

API_KEY = os.getenv("CENSUS_API_KEY")
YEAR = 2024

URL = f"https://api.census.gov/data/{YEAR}/acs/acs5"

VARIABLES = {
    "B19083_001E": "gini",
    "B19083_001M": "gini_moe",
    "B19013_001E": "median_household_income",
    "B01003_001E": "population",
    "B01002_001E": "median_age",
    "B19301_001E": "per_capita_income",
    "B17001_001E": "poverty_population",
    "B17001_002E": "below_poverty",
    "B23025_001E": "working_age_population",
    "B23025_002E": "labor_force",
    "B23025_003E": "civilian_labor_force",
    "B23025_005E": "unemployed",
    "B15003_001E": "education_population",
    "B15003_022E": "bachelors",
    "B15003_023E": "masters",
    "B15003_024E": "professional_degree",
    "B15003_025E": "doctorate",
    "B25077_001E": "median_home_value",
    "B25064_001E": "median_rent",
    "B25003_001E": "occupied_housing",
    "B25003_002E": "owner_occupied",
    "B25010_001E": "average_household_size"
}


def collect_data():
    if not API_KEY:
        raise ValueError("Census API key is missing.")

    params = {
        "get": "NAME," + ",".join(VARIABLES.keys()),
        "for": "county:*",
        "in": "state:*",
        "key": API_KEY
    }

    print(f"Collecting {YEAR} ACS county data...")

    response = requests.get(URL, params=params, timeout=60)

    if response.status_code != 200:
        raise RuntimeError(
            f"Census API returned status {response.status_code}"
        )

    data = response.json()

    df = pd.DataFrame(data[1:], columns=data[0])

    # Rename Census variables
    df = df.rename(columns=VARIABLES)
    df = df.rename(columns={"NAME": "county_name"})

    # Create a unique county identifier
    df["fips"] = df["state"] + df["county"]

    # Exclude territories
    df = df[df["state"].astype(int) < 60].copy()

    # Convert Census estimates to numeric values
    for column in VARIABLES.values():
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df["year"] = YEAR

    # Save the collected dataset
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"counties_{YEAR}.csv"
    df.to_csv(output_file, index=False)

    print("\nData collection complete.")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Unique counties: {df['fips'].nunique()}")
    print(f"Saved to: {output_file}")

    print("\nSample data:")
    print(df[["county_name", "fips", "gini",
              "median_household_income"]].head())

    print("\nGini coefficient statistics:")
    print(df["gini"].describe())


if __name__ == "__main__":
    collect_data()
