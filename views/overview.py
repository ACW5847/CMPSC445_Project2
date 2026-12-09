import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from utils import (
    BLUE, load_data, load_historical_data,
    load_model, load_metadata,
    load_model_comparison, load_predictions,
    load_feature_importance
)


def render(df, county_data):
    st.title("Economic Polarization Dashboard")

    st.write(
        "Explore income inequality across U.S. counties "
        "through socioeconomic data, historical trends, "
        "and machine learning predictions."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Counties",
        f"{len(df):,}"
    )

    col2.metric(
        "Average Gini",
        f"{df['gini'].mean():.4f}"
    )

    col3.metric(
        "Median County Household Income",
        f"${df['median_household_income'].median():,.0f}"
    )

    col4.metric(
        "Dataset Year",
        "2024"
    )

    st.divider()

    st.subheader("Understanding Income Inequality")

    st.write(
        "The Gini coefficient measures how equally income "
        "is distributed within a population. A value closer "
        "to 0 represents greater income equality, while a "
        "value closer to 1 represents greater inequality."
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            df,
            x="gini",
            nbins=40,
            title="Distribution of Income Inequality",
            labels={"gini": "Gini Coefficient"},
            color_discrete_sequence=[BLUE]
        )

        st.plotly_chart(fig, width="stretch")

    with col2:

        top_counties = df.nlargest(10, "gini")

        fig = px.bar(
            top_counties.sort_values("gini"),
            x="gini",
            y="county_name",
            orientation="h",
            title="Top 10 Counties by Income Inequality",
            labels={
                "gini": "Gini Coefficient",
                "county_name": "County"
            },
            color_discrete_sequence=[BLUE]
        )

        st.plotly_chart(fig, width="stretch")

    st.subheader("Income and Inequality")

    fig = px.scatter(
        df,
        x="median_household_income",
        y="gini",
        hover_name="county_name",
        labels={
            "median_household_income":
                "Median Household Income",
            "gini": "Gini Coefficient"
        },
        color_discrete_sequence=[BLUE],
        opacity=0.6
    )

    st.plotly_chart(fig, width="stretch")

    with st.expander("View County Dataset"):

        st.dataframe(
            df,
            width="stretch"
        )

