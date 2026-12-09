import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BLUE = "#2563EB"


# ==========================================
# LOAD DATA AND MACHINE LEARNING MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(
        BASE_DIR / "data/processed/counties_2024.csv"
    )


@st.cache_data
def load_historical_data():
    return pd.read_csv(
        BASE_DIR / "data/processed/historical_inequality.csv"
    )


@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "results/ml/best_model.pkl"
    )


@st.cache_data
def load_metadata():
    with open(
        BASE_DIR / "results/ml/model_metadata.json"
    ) as file:
        return json.load(file)


@st.cache_data
def load_model_comparison():
    return pd.read_csv(
        BASE_DIR / "results/ml/model_comparison.csv"
    )


@st.cache_data
def load_predictions():
    return pd.read_csv(
        BASE_DIR / "results/ml/county_predictions.csv"
    )


@st.cache_data
def load_feature_importance():
    return pd.read_csv(
        BASE_DIR / "results/ml/feature_importance.csv"
    )


