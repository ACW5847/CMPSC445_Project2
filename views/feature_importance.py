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
    st.title("Socioeconomic Feature Importance")

    st.write(
        "Explore which socioeconomic factors contribute "
        "most to the model's income inequality predictions."
    )

    importance = load_feature_importance().copy()

    importance = importance.sort_values(
        "importance_mean",
        ascending=False
    )

    importance["Feature Name"] = (
        importance["feature"]
        .str.replace("_", " ")
        .str.title()
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Features",
        len(importance)
    )

    col2.metric(
        "Most Important Feature",
        importance.iloc[0]["Feature Name"]
    )

    col3.metric(
        "Highest Importance Score",
        f"{importance.iloc[0]['importance_mean']:.5f}"
    )

    st.divider()

    st.subheader("Feature Importance Rankings")

    number_features = st.slider(
        "Number of Features to Display",
        min_value=1,
        max_value=len(importance),
        value=min(10, len(importance))
    )

    top_features = importance.head(
        number_features
    ).sort_values("importance_mean")

    fig = px.bar(
        top_features,
        x="importance_mean",
        y="Feature Name",
        orientation="h",
        error_x="importance_std",
        title="Permutation Feature Importance",
        labels={
            "importance_mean": "Mean Importance Score",
            "Feature Name": "Socioeconomic Feature"
        },
        color_discrete_sequence=[BLUE]
    )

    fig.update_layout(
        height=max(350, number_features * 40)
    )

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Higher permutation importance scores indicate "
        "that the model relies more heavily on a feature. "
        "Error bars represent the standard deviation "
        "of the importance scores."
    )

    st.divider()

    st.subheader("Top Five Predictive Factors")

    descriptions = {
        "per_capita_income":
            "Average income per person within a county.",

        "median_household_income":
            "The middle household income value within a county.",

        "poverty_rate":
            "The percentage of people living below the poverty line.",

        "labor_participation_rate":
            "The percentage of the relevant population "
            "participating in the labor force.",

        "average_household_size":
            "The average number of people living in a household."
    }

    for rank, (_, feature) in enumerate(
        importance.head(5).iterrows(),
        start=1
    ):

        with st.container(border=True):

            col1, col2 = st.columns([3, 1])

            with col1:

                st.markdown(
                    f"**{rank}. {feature['Feature Name']}**"
                )

                st.write(
                    descriptions.get(
                        feature["feature"],
                        "Socioeconomic predictor used by the model."
                    )
                )

            with col2:

                st.metric(
                    "Importance",
                    f"{feature['importance_mean']:.5f}"
                )

    st.divider()

    st.subheader("Explore Feature Relationships")

    available_features = [
        feature
        for feature in importance["feature"]
        if feature in df.columns
    ]

    selected_feature = st.selectbox(
        "Select a Socioeconomic Feature",
        available_features,
        format_func=lambda feature:
            feature.replace("_", " ").title()
    )

    feature_name = (
        selected_feature.replace("_", " ").title()
    )

    fig = px.scatter(
        df,
        x=selected_feature,
        y="gini",
        hover_name="county_name",
        title=f"{feature_name} vs. Income Inequality",
        labels={
            selected_feature: feature_name,
            "gini": "Gini Coefficient"
        },
        opacity=0.6,
        color_discrete_sequence=[BLUE]
    )

    st.plotly_chart(fig, width="stretch")

    correlation = df[selected_feature].corr(
        df["gini"]
    )

    st.metric(
        "Pearson Correlation with Gini",
        f"{correlation:.4f}"
    )

    st.caption(
        "Correlation measures the strength and direction "
        "of a linear relationship between two variables."
    )

    with st.expander("View Complete Feature Importance Data"):

        st.dataframe(
            importance[
                [
                    "Feature Name",
                    "importance_mean",
                    "importance_std"
                ]
            ],
            width="stretch",
            hide_index=True
        )

    st.info(
        "Feature importance and correlation identify "
        "predictive relationships. They do not prove "
        "that a socioeconomic factor causes income inequality."
    )

