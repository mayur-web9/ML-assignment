# High-Level Design (HLD)
## Cryptocurrency Volatility Forecasting System

### 1. Purpose

Provide a system that ingests historical daily OHLCV + market-cap data for
multiple cryptocurrencies and forecasts each coin's **realized volatility
over the next 7 trading days**, enabling traders and risk teams to
proactively adjust position sizing, hedging, or trading strategy ahead of
turbulent periods.

### 2. System Context

```
┌────────────────┐     ┌───────────────────┐     ┌──────────────────────┐
│  Raw dataset    │ --> │  Offline ML        │ --> │  Trained model +      │
│  (CSV, 53+      │     │  Pipeline           │     │  scaler artifacts     │
│  coins, daily)  │     │  (this repo /src)   │     │  (models/*.pkl,*.json)│
└────────────────┘     └───────────────────┘     └──────────┬───────────┘
                                                              │
                                                              v
                                                   ┌───────────────────────┐
                                                   │  Streamlit local app   │
                                                   │  (app/streamlit_app.py)│
                                                   │  - historical explorer │
                                                   │  - manual "what-if"     │
                                                   │    forecast input       │
                                                   └───────────────────────┘
```

### 3. Major Components

| Component | Responsibility |
|---|---|
| **Preprocessing** | Load raw CSV, enforce types, handle missing/duplicate/invalid rows, retain coins with sufficient history |
| **Feature Engineering** | Compute returns, rolling volatility, moving averages, Bollinger Bands, ATR, liquidity ratios, and the forward-looking volatility target |
| **EDA** | Produce summary statistics and visualizations to validate assumptions and guide feature selection |
| **Model Training** | Compare baseline models, tune the best-performing model, evaluate on a held-out chronological test set, persist artifacts |
| **Deployment (Streamlit app)** | Load persisted artifacts and serve interactive predictions locally |

### 4. Design Principles

- **No look-ahead leakage:** all engineered *features* use only information
  available up to the prediction date; only the *target* looks forward
  (that's what we're trying to predict).
- **Chronological, per-coin train/test split** (80/20 by time within each
  coin) rather than a random shuffle split, so evaluation reflects genuine
  out-of-sample forecasting performance.
- **Scale-invariant features:** ratios and rolling statistics instead of raw
  price levels, so one model generalizes across coins spanning cents to
  tens of thousands of dollars.
- **Reproducibility:** every pipeline stage is a standalone script reading
  from and writing to disk, so any stage can be re-run independently.

### 5. Technology Choices

| Concern | Choice | Rationale |
|---|---|---|
| Data manipulation | pandas / numpy | Standard, well-supported for tabular time-series work |
| Modeling | scikit-learn (Linear Regression, Random Forest, Gradient Boosting) | Mature, interpretable, fast to train/tune on tabular data; no GPU dependency |
| Visualization | matplotlib / seaborn | Standard plotting stack for EDA reporting |
| Deployment | Streamlit | Fastest path to an interactive local demo without building a separate frontend |
| Serialization | joblib | Standard for scikit-learn model persistence |

### 6. Non-Functional Considerations

- **Performance:** training completes in well under a minute on a single
  CPU core; inference is near-instantaneous (tree ensemble on ~16 features).
- **Scalability:** the pipeline is coin-agnostic; adding new coins/dates only
  requires re-running preprocessing → feature engineering → training.
- **Interpretability:** feature importances and a Low/Medium/High
  classification view are provided alongside raw regression output so
  non-technical stakeholders can act on the forecast.
