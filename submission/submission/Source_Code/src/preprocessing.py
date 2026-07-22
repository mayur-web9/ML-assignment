"""
preprocessing.py
----------------
Loads the raw cryptocurrency OHLCV dataset, cleans it, and prepares it
for feature engineering.

Steps performed:
    1. Load raw CSV
    2. Drop redundant index column
    3. Parse dates and sort chronologically within each coin
    4. Handle missing values (forward-fill within a coin, then drop
       any residual rows that still have gaps)
    5. Remove impossible/zero-price rows that would break log-returns
    6. Keep only coins with enough history to compute rolling features
    7. Save the cleaned dataset to disk
"""

import pandas as pd
import numpy as np
import os

RAW_PATH = "/home/claude/data/dataset.csv"
CLEAN_PATH = "/home/claude/project/data/clean_dataset.csv"
MIN_HISTORY_DAYS = 200  # coins with fewer daily records are dropped


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- parse types -------------------------------------------------
    df["date"] = pd.to_datetime(df["date"])
    numeric_cols = ["open", "high", "low", "close", "volume", "marketCap"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # --- sort -----------------------------------------------------
    df = df.sort_values(["crypto_name", "date"]).reset_index(drop=True)

    # --- handle missing values --------------------------------------
    # forward-fill price gaps per coin (common for illiquid days),
    # then drop rows that are still incomplete (e.g. the very first
    # row of a coin with no prior value to fill from)
    df[numeric_cols] = df.groupby("crypto_name")[numeric_cols].ffill()
    df = df.dropna(subset=numeric_cols)

    # --- remove degenerate rows -------------------------------------
    # a close/open price of 0 makes returns undefined (division by 0)
    df = df[(df["open"] > 0) & (df["close"] > 0) & (df["high"] > 0) & (df["low"] > 0)]

    # basic OHLC consistency: high should be >= low
    df = df[df["high"] >= df["low"]]

    # --- drop duplicate (coin, date) rows ----------------------------
    df = df.drop_duplicates(subset=["crypto_name", "date"])

    # --- keep coins with enough history for rolling-window features -
    counts = df["crypto_name"].value_counts()
    keep_coins = counts[counts >= MIN_HISTORY_DAYS].index
    df = df[df["crypto_name"].isin(keep_coins)]

    df = df.sort_values(["crypto_name", "date"]).reset_index(drop=True)
    return df


def main():
    os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)
    raw = load_raw()
    print(f"Raw shape: {raw.shape}")
    cleaned = clean(raw)
    print(f"Cleaned shape: {cleaned.shape}")
    print(f"Coins retained ({cleaned['crypto_name'].nunique()}): "
          f"{sorted(cleaned['crypto_name'].unique())}")
    cleaned.to_csv(CLEAN_PATH, index=False)
    print(f"Saved cleaned dataset -> {CLEAN_PATH}")


if __name__ == "__main__":
    main()
