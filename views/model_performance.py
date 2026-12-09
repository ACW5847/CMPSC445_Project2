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
    st.title("Machine Learning Model Performance")

    st.write(
        "Compare the performance of four machine learning "
        "models trained to predict county-level income inequality."
    )

    comparison = load_model_comparison()
    predictions = load_predictions()
    metadata = load_metadata()

    best_model = comparison.loc[
        comparison["RMSE"].idxmin()
    ]

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Best Model",
        best_model["model"]
    )

    col2.metric(
        "MAE",
        f"{best_model['MAE']:.5f}"
    )

    col3.metric(
        "RMSE",
        f"{best_model['RMSE']:.5f}"
    )

    col4.metric(
        "R² Score",
        f"{best_model['R2']:.2%}"
    )

    st.divider()

    st.subheader("Model Training Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training Samples",
        f"{metadata['training_rows']:,}"
    )

    col2.metric(
        "Testing Samples",
        f"{len(predictions):,}"
    )

    col3.metric(
        "Input Features",
        len(metadata["features"])
    )

    st.caption(
        "The dataset was divided into approximately "
        "80% training data and 20% testing data."
    )

    st.divider()

    st.subheader("Compare Machine Learning Models")

    selected_metric = st.selectbox(
        "Select Evaluation Metric",
        ["R2", "MAE", "RMSE"]
    )

    metric_names = {
        "R2": "R² Score",
        "MAE": "Mean Absolute Error",
        "RMSE": "Root Mean Squared Error"
    }

    chart_data = comparison.sort_values(
        selected_metric,
        ascending=(selected_metric != "R2")
    )

    fig = px.bar(
        chart_data,
        x="model",
        y=selected_metric,
        color="model",
        title=f"Model Comparison: {metric_names[selected_metric]}",
        labels={
            "model": "Machine Learning Model",
            selected_metric: metric_names[selected_metric]
        },
        text_auto=".5f",
        color_discrete_map={
            "Linear Regression": "#2563EB",
            "Ridge Regression": "#60A5FA",
            "Gradient Boosting": "#64748B",
            "Random Forest": "#94A3B8"
        }
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(fig, width="stretch")

    if selected_metric == "R2":

        st.caption(
            "Higher R² values indicate that the model "
            "explains more variation in the target variable."
        )

    else:

        st.caption(
            "Lower error values indicate better "
            "prediction performance."
        )

    st.subheader("Complete Model Comparison")

    st.dataframe(
        comparison.round(5),
        width="stretch",
        hide_index=True
    )

    st.divider()

    st.subheader("Actual vs. Predicted Income Inequality")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.scatter(
            predictions,
            x="actual_gini",
            y="predicted_gini",
            hover_name="county_name",
            title="Actual vs. Predicted Gini",
            labels={
                "actual_gini": "Actual Gini",
                "predicted_gini": "Predicted Gini"
            },
            opacity=0.6,
            color_discrete_sequence=[BLUE]
        )

        minimum = min(
            predictions["actual_gini"].min(),
            predictions["predicted_gini"].min()
        )

        maximum = max(
            predictions["actual_gini"].max(),
            predictions["predicted_gini"].max()
        )

        fig.add_shape(
            type="line",
            x0=minimum,
            y0=minimum,
            x1=maximum,
            y1=maximum,
            line=dict(
                color="red",
                dash="dash"
            )
        )

        fig.update_xaxes(
            range=[minimum, maximum]
        )

        fig.update_yaxes(
            range=[minimum, maximum],
            scaleanchor="x",
            scaleratio=1
        )

        st.plotly_chart(fig, width="stretch")

        st.caption(
            "The dashed line represents perfect predictions."
        )

    with col2:

        fig = px.histogram(
            predictions,
            x="residual",
            nbins=30,
            title="Distribution of Prediction Errors",
            labels={
                "residual": "Actual Gini - Predicted Gini"
            },
            color_discrete_sequence=[BLUE]
        )

        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color="red"
        )

        st.plotly_chart(fig, width="stretch")

        st.caption(
            "Residual values closer to zero indicate "
            "more accurate predictions."
        )

    st.divider()

    st.subheader("Explore Test County Predictions")

    selected_test_county = st.selectbox(
        "Select a Test County",
        sorted(predictions["county_name"].unique())
    )

    result = predictions[
        predictions["county_name"] == selected_test_county
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Actual Gini",
        f"{result['actual_gini']:.4f}"
    )

    col2.metric(
        "Predicted Gini",
        f"{result['predicted_gini']:.4f}"
    )

    col3.metric(
        "Absolute Prediction Error",
        f"{abs(result['residual']):.4f}"
    )

    with st.expander("View All Test Predictions"):

        st.dataframe(
            predictions,
            width="stretch",
            hide_index=True
        )

    st.success(
        f"{best_model['model']} achieved the lowest RMSE "
        f"and explains approximately "
        f"{best_model['R2']:.1%} of the variation "
        "in income inequality in the test dataset."
    )

