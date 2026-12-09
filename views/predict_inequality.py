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
    st.title("Predict Income Inequality")

    st.write(
        "Use the trained machine learning model to explore "
        "how different socioeconomic conditions affect "
        "predicted income inequality."
    )

    model = load_model()
    metadata = load_metadata()
    features = metadata["features"]

    st.divider()

    st.subheader("Select a Baseline County")

    st.write(
        "Choose a county to automatically populate "
        "the socioeconomic input values."
    )

    col1, col2 = st.columns(2)

    with col1:

        selected_state = st.selectbox(
            "Select State",
            sorted(county_data["state_name"].unique()),
            key="predict_state"
        )

    state_counties = county_data[
        county_data["state_name"] == selected_state
    ]

    with col2:

        selected_county = st.selectbox(
            "Select County",
            sorted(state_counties["county_name"].unique()),
            key="predict_county"
        )

    selected_row = state_counties[
        state_counties["county_name"] == selected_county
    ]

    county = selected_row.iloc[0]

    baseline_prediction = float(
        model.predict(selected_row[features])[0]
    )

    county_key = str(county["fips"])

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Actual County Gini",
        f"{county['gini']:.4f}"
    )

    col2.metric(
        "Baseline Predicted Gini",
        f"{baseline_prediction:.4f}"
    )

    col3.metric(
        "Model",
        metadata["model_name"]
    )

    st.divider()

    st.subheader("Adjust Socioeconomic Conditions")

    st.write(
        "Modify any of the following values and click "
        "Predict Income Inequality to generate a new prediction."
    )

    with st.form(key=f"prediction_form_{county_key}"):

        st.markdown("#### Income and Employment")

        col1, col2, col3 = st.columns(3)

        with col1:

            median_household_income = st.number_input(
                "Median Household Income ($)",
                min_value=1.0,
                value=float(county["median_household_income"]),
                step=1000.0,
                key=f"income_{county_key}"
            )

            poverty_rate = st.number_input(
                "Poverty Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(county["poverty_rate"]),
                step=0.5,
                key=f"poverty_{county_key}"
            )

        with col2:

            per_capita_income = st.number_input(
                "Per Capita Income ($)",
                min_value=0.0,
                value=float(county["per_capita_income"]),
                step=1000.0,
                key=f"per_capita_{county_key}"
            )

            unemployment_rate = st.number_input(
                "Unemployment Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(county["unemployment_rate"]),
                step=0.5,
                key=f"unemployment_{county_key}"
            )

        with col3:

            labor_participation_rate = st.number_input(
                "Labor Participation Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(county["labor_participation_rate"]),
                step=0.5,
                key=f"labor_{county_key}"
            )

        st.divider()

        st.markdown("#### Population and Demographics")

        col1, col2, col3 = st.columns(3)

        with col1:

            population = st.number_input(
                "Population",
                min_value=1,
                value=int(county["population"]),
                step=1000,
                key=f"population_{county_key}"
            )

        with col2:

            median_age = st.number_input(
                "Median Age",
                min_value=0.0,
                max_value=120.0,
                value=float(county["median_age"]),
                step=0.5,
                key=f"age_{county_key}"
            )

        with col3:

            average_household_size = st.number_input(
                "Average Household Size",
                min_value=1.0,
                value=float(county["average_household_size"]),
                step=0.1,
                key=f"household_size_{county_key}"
            )

        st.divider()

        st.markdown("#### Housing Conditions")

        col1, col2, col3 = st.columns(3)

        with col1:

            median_home_value = st.number_input(
                "Median Home Value ($)",
                min_value=0.0,
                value=float(county["median_home_value"]),
                step=5000.0,
                key=f"home_value_{county_key}"
            )

        with col2:

            median_rent = st.number_input(
                "Median Monthly Rent ($)",
                min_value=0.0,
                value=float(county["median_rent"]),
                step=50.0,
                key=f"rent_{county_key}"
            )

        with col3:

            homeownership_rate = st.number_input(
                "Homeownership Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(county["homeownership_rate"]),
                step=0.5,
                key=f"homeownership_{county_key}"
            )

        st.divider()

        st.markdown("#### Education")

        col1, col2 = st.columns(2)

        with col1:

            bachelors_or_higher_rate = st.number_input(
                "Bachelor's Degree or Higher (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(county["bachelors_or_higher_rate"]),
                step=0.5,
                key=f"bachelors_{county_key}"
            )

        with col2:

            graduate_degree_rate = st.number_input(
                "Graduate Degree Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(county["graduate_degree_rate"]),
                step=0.5,
                key=f"graduate_{county_key}"
            )

        st.divider()

        submitted = st.form_submit_button(
            "Predict Income Inequality",
            type="primary",
            width="stretch"
        )

    if submitted:

        # Validate education inputs
        if graduate_degree_rate > bachelors_or_higher_rate:

            st.error(
                "The graduate degree rate cannot exceed "
                "the bachelor's degree or higher rate."
            )

        else:

            # Apply the original preprocessing formulas
            log_population = np.log1p(population)

            home_price_to_income = (
                median_home_value /
                median_household_income
            )

            rent_to_income = (
                median_rent * 12 /
                median_household_income
            ) * 100

            # Create the machine learning input
            input_data = pd.DataFrame([{
                "median_household_income":
                    median_household_income,

                "log_population":
                    log_population,

                "median_age":
                    median_age,

                "per_capita_income":
                    per_capita_income,

                "median_home_value":
                    median_home_value,

                "median_rent":
                    median_rent,

                "average_household_size":
                    average_household_size,

                "poverty_rate":
                    poverty_rate,

                "unemployment_rate":
                    unemployment_rate,

                "labor_participation_rate":
                    labor_participation_rate,

                "bachelors_or_higher_rate":
                    bachelors_or_higher_rate,

                "graduate_degree_rate":
                    graduate_degree_rate,

                "homeownership_rate":
                    homeownership_rate,

                "home_price_to_income":
                    home_price_to_income,

                "rent_to_income":
                    rent_to_income
            }])

            # Match the original model feature order
            input_data = input_data[features]

            # Generate a live machine learning prediction
            predicted_gini = float(
                model.predict(input_data)[0]
            )

            prediction_change = (
                predicted_gini - baseline_prediction
            )

            st.divider()

            st.subheader("Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Baseline Predicted Gini",
                f"{baseline_prediction:.4f}"
            )

            col2.metric(
                "New Predicted Gini",
                f"{predicted_gini:.4f}"
            )

            col3.metric(
                "Change in Predicted Gini",
                f"{prediction_change:+.4f}",
                delta_color="off"
            )

            if not 0 <= predicted_gini <= 1:

                st.warning(
                    "The prediction is outside the usual "
                    "Gini coefficient range of 0 to 1. "
                    "Linear Regression can produce values "
                    "outside this range."
                )

            else:

                st.success(
                    f"The model predicted a Gini coefficient "
                    f"of {predicted_gini:.4f}."
                )

            # Prediction comparison chart
            comparison = pd.DataFrame({
                "Category": [
                    "Actual County Gini",
                    "Baseline Prediction",
                    "Custom Prediction",
                    "Dataset Average"
                ],
                "Gini": [
                    county["gini"],
                    baseline_prediction,
                    predicted_gini,
                    df["gini"].mean()
                ]
            })

            fig = px.bar(
                comparison,
                x="Category",
                y="Gini",
                color="Category",
                title="Income Inequality Prediction Comparison",
                text_auto=".4f",
                color_discrete_sequence=[
                    "#64748B",
                    "#60A5FA",
                    "#2563EB",
                    "#94A3B8"
                ]
            )

            fig.update_layout(showlegend=False)

            fig.update_yaxes(
                range=[
                    min(0, baseline_prediction, predicted_gini),
                    max(1, baseline_prediction, predicted_gini)
                ]
            )

            st.plotly_chart(fig, width="stretch")

            st.subheader("Interpretation")

            if abs(prediction_change) < 0.000001:

                st.info(
                    "The adjusted socioeconomic conditions "
                    "produced approximately the same predicted "
                    "income inequality as the baseline."
                )

            elif prediction_change > 0:

                st.info(
                    f"The adjusted socioeconomic conditions "
                    f"produced a predicted Gini coefficient "
                    f"that is {prediction_change:.4f} higher "
                    "than the baseline prediction."
                )

            else:

                st.info(
                    f"The adjusted socioeconomic conditions "
                    f"produced a predicted Gini coefficient "
                    f"that is {abs(prediction_change):.4f} lower "
                    "than the baseline prediction."
                )

            # Check whether inputs exceed observed data ranges
            outside_range = []

            for feature in features:

                value = input_data[feature].iloc[0]

                if (
                    value < df[feature].min() - 0.000001
                    or value > df[feature].max() + 0.000001
                ):

                    outside_range.append(
                        feature.replace("_", " ").title()
                    )

            if outside_range:

                st.warning(
                    "Some inputs are outside the observed "
                    "dataset ranges: "
                    + ", ".join(outside_range)
                    + ". These predictions may be less reliable."
                )

            st.divider()

            st.subheader("Compare Input Features")

            input_comparison = pd.DataFrame({
                "Feature": [
                    feature.replace("_", " ").title()
                    for feature in features
                ],
                "Baseline Value": [
                    float(county[feature])
                    for feature in features
                ],
                "Custom Value": [
                    float(input_data[feature].iloc[0])
                    for feature in features
                ]
            })

            st.dataframe(
                input_comparison.round(4),
                width="stretch",
                hide_index=True
            )

            with st.expander("View Calculated Model Features"):

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Log Population",
                    f"{log_population:.4f}"
                )

                col2.metric(
                    "Home Price to Income",
                    f"{home_price_to_income:.4f}"
                )

                col3.metric(
                    "Rent to Income",
                    f"{rent_to_income:.2f}%"
                )

                st.dataframe(
                    input_data,
                    width="stretch",
                    hide_index=True
                )

    st.divider()

    st.info(
        "This tool uses the trained Linear Regression model "
        "and the original preprocessing formulas. "
        "Predictions are hypothetical estimates based on "
        "2024 county-level data. They do not establish "
        "causal relationships or guarantee future outcomes."
    )
