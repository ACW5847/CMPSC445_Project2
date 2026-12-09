import streamlit as st

from utils import load_data
from views import (
    overview,
    county_explorer,
    historical_trends,
    model_performance,
    feature_importance,
    predict_inequality
)

st.set_page_config(
    page_title="Income Inequality Explorer",
    page_icon="📊",
    layout="wide"
)

df = load_data()
county_data = df.copy()

county_data["state_name"] = (
    county_data["county_name"]
    .str.rsplit(",", n=1)
    .str[-1]
    .str.strip()
)

st.sidebar.title("Income Inequality Explorer")
st.sidebar.caption("Economic Polarization Project")

pages = {
    "Overview": overview.render,
    "County Explorer": county_explorer.render,
    "Historical Trends": historical_trends.render,
    "Model Performance": model_performance.render,
    "Feature Importance": feature_importance.render,
    "Predict Inequality": predict_inequality.render
}

page = st.sidebar.radio("Navigation", list(pages))

st.sidebar.divider()
st.sidebar.caption("CMPSC 445 | Final Project")

pages[page](df, county_data)
