"""
File: data_dictionary.py
Author: Anthony Wert
Course: CMPSC 445
Project: Income Inequality Across US Counties

Description:
Generates a data dictionary documenting dataset variables and their purposes.
"""

import pandas as pd
from pathlib import Path

columns = [
    ("county_name", "Metadata", "County and state name", "Text"),
    ("fips", "Metadata", "Five-digit county FIPS identifier", "Text"),
    ("state", "Metadata", "Two-digit state FIPS code", "Text"),
    ("county", "Metadata", "Three-digit county FIPS code", "Text"),
    ("year", "Metadata", "ACS release year", "Year"),
    ("population", "Metadata", "Total county population", "People"),
    ("gini_moe", "Metadata", "Gini coefficient margin of error", "Index"),
    ("median_household_income", "Feature", "Median annual household income", "USD"),
    ("log_population", "Feature", "Natural logarithm of population plus one", "Log"),
    ("median_age", "Feature", "Median resident age", "Years"),
    ("per_capita_income", "Feature", "Annual income per person", "USD"),
    ("median_home_value", "Feature", "Median owner-occupied home value", "USD"),
    ("median_rent", "Feature", "Median monthly gross rent", "USD"),
    ("average_household_size", "Feature", "Average people per household", "People"),
    ("poverty_rate", "Feature", "Population below poverty level", "Percent"),
    ("unemployment_rate", "Feature", "Unemployed civilian labor force", "Percent"),
    ("labor_participation_rate", "Feature", "Population aged 16+ in labor force", "Percent"),
    ("bachelors_or_higher_rate", "Feature", "Adults 25+ with bachelors degree or higher", "Percent"),
    ("graduate_degree_rate", "Feature", "Adults 25+ with graduate or professional degrees", "Percent"),
    ("homeownership_rate", "Feature", "Occupied homes that are owner-occupied", "Percent"),
    ("home_price_to_income", "Feature", "Median home value divided by household income", "Ratio"),
    ("rent_to_income", "Feature", "Annualized median rent divided by median household income", "Percent"),
    ("gini", "Target", "Income inequality measured by Gini coefficient", "Index 0-1")
]

dictionary = pd.DataFrame(
    columns,
    columns=["column", "role", "description", "unit"]
)

output = Path("data/data_dictionary.csv")
output.parent.mkdir(parents=True, exist_ok=True)

dictionary.to_csv(output, index=False)

print(f"Documented columns: {len(dictionary)}")
print(f"Saved to: {output}")
