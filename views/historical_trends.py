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
    st.title("Historical Income Inequality Trends")

    st.write(
        "Explore how income inequality has changed "
        "across U.S. counties over time."
    )

    historical_df = load_historical_data().copy()

    historical_df["state_name"] = (
        historical_df["county_name"]
        .str.rsplit(",", n=1)
        .str[-1]
        .str.strip()
    )

    historical_df = historical_df.dropna(
        subset=["gini", "year", "fips"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Earliest Year",
        str(historical_df["year"].min())
    )

    col2.metric(
        "Latest Year",
        str(historical_df["year"].max())
    )

    col3.metric(
        "Unique Counties",
        f"{historical_df['fips'].nunique():,}"
    )

    st.divider()

    st.subheader("Nationwide County-Average Trends")

    national_trend = (
        historical_df.groupby("year")["gini"]
        .mean()
        .reset_index()
        .sort_values("year")
    )

    fig = px.line(
        national_trend,
        x="year",
        y="gini",
        markers=True,
        title="Average County Income Inequality Over Time",
        labels={
            "year": "Year",
            "gini": "Average County Gini"
        },
        color_discrete_sequence=[BLUE]
    )

    fig.update_xaxes(
        tickvals=sorted(
            historical_df["year"].unique()
        )
    )

    fig.update_traces(
        line=dict(width=3),
        marker=dict(size=10)
    )

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Each available county receives equal weight. "
        "This is not the national household-level Gini "
        "coefficient. County coverage may vary by year."
    )

    st.divider()

    st.subheader("Explore County-Level Changes")

    col1, col2 = st.columns(2)

    with col1:

        selected_state = st.selectbox(
            "Select State",
            sorted(county_data["state_name"].unique()),
            key="historical_state"
        )

    state_counties = county_data[
        county_data["state_name"] == selected_state
    ]

    with col2:

        selected_county = st.selectbox(
            "Select County",
            sorted(state_counties["county_name"].unique()),
            key="historical_county"
        )

    selected_fips = state_counties.loc[
        state_counties["county_name"] == selected_county,
        "fips"
    ].iloc[0]

    county_history = historical_df[
        historical_df["fips"] == selected_fips
    ].sort_values("year")

    if county_history.empty:

        st.warning(
            "Historical data is unavailable for this county."
        )

    else:

        st.subheader(selected_county)

        first_year = int(
            county_history["year"].iloc[0]
        )

        last_year = int(
            county_history["year"].iloc[-1]
        )

        first_gini = county_history["gini"].iloc[0]
        last_gini = county_history["gini"].iloc[-1]

        change = last_gini - first_gini

        col1, col2, col3 = st.columns(3)

        col1.metric(
            f"Gini ({first_year})",
            f"{first_gini:.4f}"
        )

        col2.metric(
            f"Gini ({last_year})",
            f"{last_gini:.4f}"
        )

        if len(county_history) > 1:

            col3.metric(
                "Change in Gini",
                f"{change:+.4f}"
            )

        else:

            col3.metric(
                "Change in Gini",
                "Unavailable"
            )

        county_trend = (
            county_history.groupby("year")["gini"]
            .mean()
            .reset_index()
        )

        county_trend["Region"] = selected_county

        state_trend = (
            historical_df[
                historical_df["state_name"] == selected_state
            ]
            .groupby("year")["gini"]
            .mean()
            .reset_index()
        )

        state_trend["Region"] = "State County Average"

        national_comparison = national_trend.copy()

        national_comparison["Region"] = (
            "Nationwide County Average"
        )

        trend_comparison = pd.concat(
            [
                county_trend,
                state_trend,
                national_comparison
            ],
            ignore_index=True
        ).sort_values("year")

        fig = px.line(
            trend_comparison,
            x="year",
            y="gini",
            color="Region",
            markers=True,
            title="Historical Income Inequality Comparison",
            labels={
                "year": "Year",
                "gini": "Gini Coefficient"
            },
            color_discrete_sequence=[
                "#2563EB",
                "#F59E0B",
                "#64748B"
            ]
        )

        fig.update_xaxes(
            tickvals=sorted(
                historical_df["year"].unique()
            )
        )

        fig.update_traces(
            line=dict(width=3),
            marker=dict(size=9)
        )

        st.plotly_chart(fig, width="stretch")

        if len(county_history) < 2:

            st.info(
                "There are not enough historical observations "
                "to determine a change over time."
            )

        elif change > 0:

            st.info(
                f"Income inequality in {selected_county} "
                f"increased by {change:.4f} between "
                f"{first_year} and {last_year}."
            )

        elif change < 0:

            st.info(
                f"Income inequality in {selected_county} "
                f"decreased by {abs(change):.4f} between "
                f"{first_year} and {last_year}."
            )

        else:

            st.info(
                "The earliest and latest available "
                "Gini coefficients are equal."
            )

        st.caption(
            "These changes describe observed estimates. "
            "They do not establish statistical significance "
            "or causation."
        )

        st.subheader("Historical Population")

        fig = px.bar(
            county_history,
            x="year",
            y="population",
            title="County Population Over Time",
            labels={
                "year": "Year",
                "population": "Population"
            },
            color_discrete_sequence=[BLUE]
        )

        fig.update_xaxes(
            tickvals=sorted(
                historical_df["year"].unique()
            )
        )

        st.plotly_chart(fig, width="stretch")

        with st.expander("View Historical County Data"):

            st.dataframe(
                county_history[
                    [
                        "county_name",
                        "year",
                        "population",
                        "gini",
                        "gini_moe"
                    ]
                ],
                width="stretch"
            )

    st.info(
        "Historical analysis uses observed Census data. "
        "The machine learning model was trained using "
        "2024 socioeconomic data."
    )

