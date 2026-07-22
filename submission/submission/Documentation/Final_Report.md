# Final Report
## Cryptocurrency Volatility Forecasting

### 1. Objective

Forecast periods of heightened cryptocurrency volatility using historical
OHLCV, volume, and market-cap data, so traders/risk teams can proactively
adjust exposure ahead of turbulent markets.

### 2. Data

- Source: daily historical price/volume/market-cap records for 56
  cryptocurrencies (2013–2022).
- After cleaning (invalid prices, duplicates, short-history coins removed):
  **72,781 rows across 53 coins**.
- After feature engineering: **68,365 rows, 16 model features**, plus the
  target — **realized volatility of returns over the following 7 days**.

### 3. Feature Engineering Summary

| Category | Features added | Purpose |
|---|---|---|
| Return-based | `log_return`, rolling std/mean of returns (7/14/30d) | Capture recent volatility & momentum ("volatility clustering") |
| Trend | Moving averages (7/14/30d) and price-to-MA ratios | Capture how stretched price is relative to recent trend |
| Range-based | True Range, 14-day ATR, 20-day Bollinger Band width | Capture intraday/short-term price range expansion |
| Liquidity | Volume rate-of-change, volume/marketCap ratio (raw + 7d avg) | Capture how actively a coin is traded relative to its size |
| Market-cap | Market-cap rate-of-change | Capture broader growth/decline in a coin's valuation |

### 4. Modeling Approach

- **Target:** continuous 7-day-forward realized volatility (regression),
  with a Low/Medium/High tertile view for interpretability.
- **Split:** chronological, per-coin 80/20 train/test split (no random
  shuffling) to reflect genuine forward-looking evaluation and avoid
  leakage across time.
- **Models compared:** Linear Regression (baseline), Random Forest,
  Gradient Boosting.
- **Tuning:** `RandomizedSearchCV` with `GroupKFold` (grouped by coin) on
  the Random Forest, which had the best baseline RMSE.

### 5. Results

| Model | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---|---|---|
| Linear Regression | 0.0866 | 0.0271 | -0.096 |
| Random Forest | 0.0785 | 0.0243 | 0.098 |
| Gradient Boosting | 0.0786 | 0.0242 | 0.098 |
| **Random Forest (tuned)** | **0.0784** | **0.0240** | **0.101** |

The tuned Random Forest is the best model, modestly but consistently
outperforming both the linear baseline and untuned tree ensembles.

**Classification view** (Low/Medium/High, from the same tuned regressor's
predictions): **59.3% accuracy, 0.59 macro-F1** — well above the 33.3%
random-guess baseline for a 3-class problem, with strongest performance
distinguishing "Low" volatility periods (93% precision) and reasonable
separation of "Medium" vs "High".

**Top feature importances** (tuned Random Forest):

| Rank | Feature | Importance |
|---|---|---|
| 1 | `ret_std_30d` (30-day rolling volatility) | 0.211 |
| 2 | `ret_std_14d` | 0.157 |
| 3 | `bb_width_20d` (Bollinger Band width) | 0.111 |
| 4 | `ret_std_7d` | 0.102 |
| 5 | `ma_ratio_30d` | 0.071 |

Recent realized volatility dominates the model — consistent with the
well-documented "volatility clustering" property of financial return series
(calm periods tend to stay calm, turbulent periods tend to stay turbulent).

### 6. Interpretation & Caveats

- Financial volatility is inherently noisy and only partially predictable
  from historical data alone; an R² of ~0.10 is modest in absolute terms but
  is broadly in line with what's achievable for short-horizon crypto
  volatility forecasting using only price/volume history (no order-book,
  sentiment, or macro data).
- The **classification view is more actionable in practice** than the raw
  regression number: correctly flagging "this coin is entering a High
  volatility regime" with ~59% accuracy (vs. 33% random) still provides
  meaningful risk-management signal, especially combined with the "Low"
  class's high precision (93%) — the model is particularly reliable at
  identifying genuinely calm periods.
- Results vary materially by coin; well-established coins (Bitcoin, Ethereum,
  Litecoin) have the longest, most reliable histories, while newer/smaller
  tokens contribute noisier, shorter series.

### 7. Deliverables

1. **Cleaned & feature-engineered datasets** (`data/`)
2. **Trained model + preprocessing artifacts** (`models/`)
3. **EDA report with visualizations** (`reports/EDA_Report.md`, `plots/`)
4. **Model evaluation reports** (`reports/model_comparison.csv`,
   `reports/feature_importance.csv`, `reports/classification_report.txt`)
5. **Architecture & design documentation** (`HLD.md`, `LLD.md`,
   `Pipeline_Architecture.md`)
6. **Local deployment** — Streamlit app (`app/streamlit_app.py`) supporting
   both historical exploration and manual "what-if" forecasting

### 8. Possible Future Improvements

- Incorporate on-chain metrics, social/sentiment data, or macro indicators
  (e.g., DXY, equity indices) as additional features.
- Try sequence models (LSTM/GRU) or gradient-boosted libraries (XGBoost/
  LightGBM) for potentially stronger non-linear temporal patterns.
- Forecast multiple horizons (1-day, 7-day, 30-day) as separate targets or a
  multi-output model.
- Add a monitoring/retraining loop so the model adapts as market regimes
  shift over time.
