"""
feature_engineering.py
-----------------------
Builds model-ready features from the cleaned OHLCV dataset and defines
the prediction target: FUTURE realized volatility over the next 7 days.

Target definition
------------------
For every (coin, date) row we compute the standard deviation of daily
log-returns over the *following* 7 trading days. This is what a trader
actually wants to forecast -- "how volatile will this coin be over the
next week?" -- using only information available up to `date` (no
look-ahead in the FEATURES, only in the TARGET, which is the label we
are trying to predict).

We also derive a 3-class label (Low / Medium / High) by tertiles of the
target for classification-style reporting, even though the primary
model is a regressor (RMSE / MAE / R2 as required by the brief).

Engineered features
--------------------
Price/return based:
    - daily log return
    - rolling mean / std of returns (7, 14, 30 day)      <- past volatility
    - moving averages of close (7, 14, 30 day) and their ratio to close
Volatility / range indicators:
    - True Range and Average True Range (ATR, 14 day)
    - Bollinger Band width (20 day, 2 std)
Volume / liquidity:
    - volume rate of change
    - liquidity ratio = volume / marketCap
    - rolling mean of liquidity ratio (7 day)
Market cap:
    - marketCap rate of change
"""

import pandas as pd
import numpy as np
import os

CLEAN_PATH = "/home/claude/project/data/clean_dataset.csv"
FEATURED_PATH = "/home/claude/project/data/featured_dataset.csv"

FUTURE_WINDOW = 7   # days ahead we forecast volatility for
PAST_WINDOWS = [7, 14, 30]


def add_features_for_coin(g: pd.DataFrame) -> pd.DataFrame:
    coin_name = g.name
    g = g.sort_values("date").reset_index(drop=True)

    # --- returns -----------------------------------------------------
    g["log_return"] = np.log(g["close"] / g["close"].shift(1))

    # --- past rolling volatility & moving averages --------------------
    for w in PAST_WINDOWS:
        g[f"ret_std_{w}d"] = g["log_return"].rolling(w).std()
        g[f"ret_mean_{w}d"] = g["log_return"].rolling(w).mean()
        g[f"ma_{w}d"] = g["close"].rolling(w).mean()
        g[f"ma_ratio_{w}d"] = g["close"] / g[f"ma_{w}d"]

    # --- True Range / ATR ---------------------------------------------
    prev_close = g["close"].shift(1)
    tr = pd.concat([
        g["high"] - g["low"],
        (g["high"] - prev_close).abs(),
        (g["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    g["true_range"] = tr
    g["atr_14d"] = tr.rolling(14).mean()

    # --- Bollinger Band width (20d, 2 std) ------------------------------
    bb_mid = g["close"].rolling(20).mean()
    bb_std = g["close"].rolling(20).std()
    g["bb_width_20d"] = ((bb_mid + 2 * bb_std) - (bb_mid - 2 * bb_std)) / bb_mid

    # --- volume / liquidity ---------------------------------------------
    g["volume_roc"] = g["volume"].pct_change()
    g["liquidity_ratio"] = g["volume"] / g["marketCap"].replace(0, np.nan)
    g["liquidity_ratio_7d"] = g["liquidity_ratio"].rolling(7).mean()

    # --- market cap -----------------------------------------------------
    g["marketcap_roc"] = g["marketCap"].pct_change()

    # --- TARGET: future realized volatility (next 7 days) ---------------
    # std of the *next* FUTURE_WINDOW returns, aligned to current row
    future_std = (
        g["log_return"].shift(-1).rolling(FUTURE_WINDOW).std().shift(-(FUTURE_WINDOW - 1))
    )
    g["target_future_vol_7d"] = future_std
    g["crypto_name"] = coin_name

    return g


def build_features() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_PATH, parse_dates=["date"])
    out = df.groupby("crypto_name", group_keys=False).apply(add_features_for_coin)

    # drop rows where features or target could not be computed
    # (start/end of each coin's series)
    feature_cols = [c for c in out.columns if c not in
                    ["date", "crypto_name", "open", "high", "low", "close",
                     "volume", "marketCap", "timestamp"]]
    out = out.dropna(subset=feature_cols + ["target_future_vol_7d"])
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols)

    # 3-class label from tertiles (computed on the full retained set)
    q1, q2 = out["target_future_vol_7d"].quantile([1/3, 2/3])
    out["volatility_class"] = pd.cut(
        out["target_future_vol_7d"],
        bins=[-np.inf, q1, q2, np.inf],
        labels=["Low", "Medium", "High"],
    )

    out = out.sort_values(["crypto_name", "date"]).reset_index(drop=True)
    return out


def main():
    os.makedirs(os.path.dirname(FEATURED_PATH), exist_ok=True)
    feat = build_features()
    print(f"Featured dataset shape: {feat.shape}")
    print(f"Coins: {feat['crypto_name'].nunique()}")
    print(feat["volatility_class"].value_counts())
    feat.to_csv(FEATURED_PATH, index=False)
    print(f"Saved -> {FEATURED_PATH}")


if __name__ == "__main__":
    main()
