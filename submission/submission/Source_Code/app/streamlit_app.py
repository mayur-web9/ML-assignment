"""
streamlit_app.py
-----------------
Local deployment of the cryptocurrency volatility forecasting model.

Run with:
    streamlit run streamlit_app.py

The app lets a user either:
  (A) pick a coin + date from the historical dataset and see the
      model's forecast vs. what actually happened, or
  (B) manually enter recent OHLCV-derived feature values and get a
      live volatility forecast + Low/Medium/High classification.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "models", "volatility_model.pkl")
SCALER_PATH = os.path.join(BASE, "models", "scaler.pkl")
FEATURES_PATH = os.path.join(BASE, "models", "feature_columns.json")
THRESHOLDS_PATH = os.path.join(BASE, "models", "class_thresholds.json")
DATA_PATH = os.path.join(BASE, "data", "featured_dataset.csv")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(FEATURES_PATH) as f:
        feature_cols = json.load(f)
    with open(THRESHOLDS_PATH) as f:
        thresholds = json.load(f)
    return model, scaler, feature_cols, thresholds


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["date"])


def classify(value, q1, q2):
    if value <= q1:
        return "Low"
    elif value <= q2:
        return "Medium"
    return "High"


def main():
    st.set_page_config(page_title="Crypto Volatility Forecaster", layout="wide")
    st.title("Cryptocurrency Volatility Forecaster")
    st.caption(
        "Predicts the realized volatility of a coin's returns over the "
        "NEXT 7 trading days, based on recent price/volume behaviour."
    )

    model, scaler, feature_cols, thresholds = load_artifacts()
    df = load_data()

    tab1, tab2 = st.tabs(["Explore historical predictions", "Manual feature input"])

    # ---------------------------------------------------------------
    # TAB 1: pick coin + date from history
    # ---------------------------------------------------------------
    with tab1:
        coins = sorted(df["crypto_name"].unique())
        coin = st.selectbox("Select a cryptocurrency", coins, index=coins.index("Bitcoin") if "Bitcoin" in coins else 0)
        coin_df = df[df["crypto_name"] == coin].sort_values("date")

        min_date, max_date = coin_df["date"].min(), coin_df["date"].max()
        sel_date = st.slider(
            "Select date", min_value=min_date.to_pydatetime(),
            max_value=max_date.to_pydatetime(), value=max_date.to_pydatetime(),
        )
        row = coin_df.iloc[(coin_df["date"] - pd.Timestamp(sel_date)).abs().argsort()[:1]]

        if not row.empty:
            X = row[feature_cols]
            X_s = scaler.transform(X)
            pred = model.predict(X_s)[0]
            actual = row["target_future_vol_7d"].values[0]

            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted 7-day volatility", f"{pred:.4f}")
            c2.metric("Actual 7-day volatility", f"{actual:.4f}")
            c3.metric("Predicted class", classify(pred, thresholds["q1"], thresholds["q2"]))

            st.line_chart(coin_df.set_index("date")["close"], height=250)
            st.caption(f"{coin} closing price history")

    # ---------------------------------------------------------------
    # TAB 2: manual entry
    # ---------------------------------------------------------------
    with tab2:
        st.write("Enter recent market indicators manually to get a forecast:")
        cols = st.columns(3)
        manual_values = {}
        for i, feat in enumerate(feature_cols):
            default = float(df[feat].median())
            with cols[i % 3]:
                manual_values[feat] = st.number_input(feat, value=default, format="%.6f")

        if st.button("Predict volatility"):
            X = pd.DataFrame([manual_values])[feature_cols]
            X_s = scaler.transform(X)
            pred = model.predict(X_s)[0]
            cls = classify(pred, thresholds["q1"], thresholds["q2"])
            st.success(f"Predicted 7-day forward volatility: **{pred:.4f}**  ->  **{cls}**")


if __name__ == "__main__":
    main()
