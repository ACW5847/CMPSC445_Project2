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
    st.title("County Explorer")

    st.write(
        "Explore socioeconomic conditions and income "
        "inequality in individual U.S. counties."
    )

    model = load_model()
    metadata = load_metadata()
    features = metadata["features"]

    col1, col2 = st.columns(2)

    with col1:

        selected_state = st.selectbox(
            "Select State",
            sorted(county_data["state_name"].unique())
        )

    state_data = county_data[
        county_data["state_name"] == selected_state
    ]

    with col2:

        selected_county = st.selectbox(
            "Select County",
            sorted(state_data["county_name"].unique())
        )

    selected_row = state_data[
        state_data["county_name"] == selected_county
    ]

    county = selected_row.iloc[0]

    predicted_gini = float(
        model.predict(selected_row[features])[0]
    )

    st.divider()

    st.subheader(selected_county)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Population",
        f"{county['population']:,.0f}"
    )

    col2.metric(
        "Median Household Income",
        f"${county['median_household_income']:,.0f}"
    )

    col3.metric(
        "Actual Gini",
        f"{county['gini']:.4f}"
    )

    col4.metric(
        "Predicted Gini",
        f"{predicted_gini:.4f}"
    )

    st.divider()

    st.subheader("Socioeconomic Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Poverty Rate",
        f"{county['poverty_rate']:.2f}%"
    )

    col2.metric(
        "Unemployment Rate",
        f"{county['unemployment_rate']:.2f}%"
    )

    col3.metric(
        "Median Home Value",
        f"${county['median_home_value']:,.0f}"
    )

    col4.metric(
        "Median Age",
        f"{county['median_age']:.1f}"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        indicators = pd.DataFrame({
            "Indicator": [
                "Poverty",
                "Unemployment",
                "Labor Participation",
                "Bachelor's Degree or Higher",
                "Graduate Degree",
                "Homeownership"
            ],
            "Percentage": [
                county["poverty_rate"],
                county["unemployment_rate"],
                county["labor_participation_rate"],
                county["bachelors_or_higher_rate"],
                county["graduate_degree_rate"],
                county["homeownership_rate"]
            ]
        })

        fig = px.bar(
            indicators,
            x="Percentage",
            y="Indicator",
            orientation="h",
            title="Socioeconomic Indicators",
            color_discrete_sequence=[BLUE]
        )

        fig.update_xaxes(range=[0, 100])

        st.plotly_chart(fig, width="stretch")

    with col2:

        comparison = pd.DataFrame({
            "Category": [
                "Actual Gini",
                "Predicted Gini",
                "State Average",
                "Dataset Average"
            ],
            "Gini": [
                county["gini"],
                predicted_gini,
                state_data["gini"].mean(),
                df["gini"].mean()
            ]
        })

        fig = px.bar(
            comparison,
            x="Category",
            y="Gini",
            color="Category",
            title="Income Inequality Comparison",
            text_auto=".4f",
            color_discrete_sequence=[
                "#2563EB",
                "#60A5FA",
                "#64748B",
                "#94A3B8"
            ]
        )

        fig.update_yaxes(
            range=[
                min(0, predicted_gini),
                max(1, predicted_gini)
            ]
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, width="stretch")

    st.info(
        "The predicted Gini coefficient is generated "
        "using the trained Linear Regression model "
        "and 15 socioeconomic features. Predictions "
        "are estimates and do not establish causation."
    )

    if not 0 <= predicted_gini <= 1:

        st.warning(
            "The model prediction is outside the usual "
            "Gini coefficient range of 0 to 1."
        )

    with st.expander("View Complete County Data"):

        st.dataframe(
            selected_row,
            width="stretch"
        )

