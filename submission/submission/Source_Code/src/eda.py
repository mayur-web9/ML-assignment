"""
eda.py
-------
Exploratory Data Analysis on the cleaned + featured dataset.
Generates summary statistics and saves plots to /project/plots/.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

FEATURED_PATH = "/home/claude/project/data/featured_dataset.csv"
PLOTS_DIR = "/home/claude/project/plots"

sns.set_theme(style="whitegrid")


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    df = pd.read_csv(FEATURED_PATH, parse_dates=["date"])

    # ---------------------------------------------------------------
    # 1. Summary statistics
    # ---------------------------------------------------------------
    summary = df[["open", "high", "low", "close", "volume", "marketCap",
                   "log_return", "target_future_vol_7d"]].describe()
    summary.to_csv("/home/claude/project/reports/summary_statistics.csv")
    print(summary)

    # ---------------------------------------------------------------
    # 2. Bitcoin price trend over time
    # ---------------------------------------------------------------
    btc = df[df["crypto_name"] == "Bitcoin"]
    plt.figure(figsize=(10, 4.5))
    plt.plot(btc["date"], btc["close"], color="#f2a900")
    plt.title("Bitcoin Closing Price Over Time")
    plt.xlabel("Date"); plt.ylabel("Close Price (USD)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/bitcoin_price_trend.png", dpi=120)
    plt.close()

    # ---------------------------------------------------------------
    # 3. Distribution of the target (future volatility)
    # ---------------------------------------------------------------
    plt.figure(figsize=(8, 4.5))
    sns.histplot(df["target_future_vol_7d"], bins=80, kde=True, color="#4c72b0")
    plt.title("Distribution of Target: 7-Day Forward Realized Volatility")
    plt.xlabel("Future 7-day volatility (std of log returns)")
    plt.xlim(0, df["target_future_vol_7d"].quantile(0.99))
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/target_distribution.png", dpi=120)
    plt.close()

    # ---------------------------------------------------------------
    # 4. Volatility by coin (top 12 by row count)
    # ---------------------------------------------------------------
    top_coins = df["crypto_name"].value_counts().head(12).index
    plt.figure(figsize=(11, 5.5))
    sns.boxplot(
        data=df[df["crypto_name"].isin(top_coins)],
        x="crypto_name", y="target_future_vol_7d", showfliers=False,
    )
    plt.xticks(rotation=45, ha="right")
    plt.title("Forward Volatility Distribution by Coin (Top 12 by history length)")
    plt.ylabel("7-day forward volatility")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/volatility_by_coin.png", dpi=120)
    plt.close()

    # ---------------------------------------------------------------
    # 5. Correlation heatmap of engineered features
    # ---------------------------------------------------------------
    feature_cols = [
        "log_return", "ret_std_7d", "ret_std_14d", "ret_std_30d",
        "ma_ratio_7d", "ma_ratio_14d", "ma_ratio_30d",
        "atr_14d", "bb_width_20d", "volume_roc",
        "liquidity_ratio", "liquidity_ratio_7d", "marketcap_roc",
        "target_future_vol_7d",
    ]
    corr = df[feature_cols].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, linewidths=0.3)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/correlation_heatmap.png", dpi=120)
    plt.close()

    # ---------------------------------------------------------------
    # 6. Liquidity ratio vs future volatility (scatter, sampled)
    # ---------------------------------------------------------------
    sample = df.sample(min(8000, len(df)), random_state=42)
    plt.figure(figsize=(7.5, 5))
    plt.scatter(sample["liquidity_ratio"], sample["target_future_vol_7d"],
                s=6, alpha=0.3, color="#55a868")
    plt.xlim(0, sample["liquidity_ratio"].quantile(0.99))
    plt.ylim(0, sample["target_future_vol_7d"].quantile(0.99))
    plt.xlabel("Liquidity ratio (volume / marketCap)")
    plt.ylabel("Future 7-day volatility")
    plt.title("Liquidity Ratio vs Future Volatility")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/liquidity_vs_volatility.png", dpi=120)
    plt.close()

    print("EDA plots saved to", PLOTS_DIR)


if __name__ == "__main__":
    main()
