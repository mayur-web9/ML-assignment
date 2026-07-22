# Low-Level Design (LLD)
## Cryptocurrency Volatility Forecasting System

### 1. `src/preprocessing.py`

**Input:** `data/dataset.csv` (raw, 72,946 rows × 9 columns)

**Functions:**
- `load_raw(path)` — reads CSV, drops the redundant index column.
- `clean(df)`:
  1. Casts `date` to datetime; casts OHLCV/marketCap to numeric (coercing
     unparseable values to `NaN`).
  2. Sorts by `(crypto_name, date)`.
  3. Forward-fills numeric gaps **within each coin** (`groupby().ffill()`),
     then drops any row still missing a required value (e.g., a coin's very
     first row with no prior value to fill from).
  4. Drops rows with non-positive open/high/low/close (avoids
     division-by-zero in later log-return calculations) and rows where
     `high < low` (data-entry inconsistency).
  5. Drops duplicate `(crypto_name, date)` rows.
  6. Drops coins with fewer than `MIN_HISTORY_DAYS = 200` records (too short
     for reliable 30-day rolling windows).

**Output:** `data/clean_dataset.csv` (72,781 rows × 53 coins)

---

### 2. `src/feature_engineering.py`

**Input:** `data/clean_dataset.csv`

**Per-coin feature function `add_features_for_coin(g)`** (applied via
`groupby("crypto_name").apply`, sorted by date):

| Feature | Formula / definition |
|---|---|
| `log_return` | `ln(close_t / close_{t-1})` |
| `ret_std_{7,14,30}d` | rolling std of `log_return` over trailing window |
| `ret_mean_{7,14,30}d` | rolling mean of `log_return` over trailing window |
| `ma_{7,14,30}d` | rolling mean of `close` |
| `ma_ratio_{7,14,30}d` | `close / ma_{w}d` (price relative to its own moving average) |
| `true_range` | `max(high-low, \|high-prev_close\|, \|low-prev_close\|)` |
| `atr_14d` | rolling mean of `true_range` over 14 days |
| `bb_width_20d` | `((mid+2σ) - (mid-2σ)) / mid` where `mid` = 20-day SMA of close, `σ` = 20-day rolling std of close |
| `volume_roc` | `volume.pct_change()` |
| `liquidity_ratio` | `volume / marketCap` |
| `liquidity_ratio_7d` | rolling mean of `liquidity_ratio` over 7 days |
| `marketcap_roc` | `marketCap.pct_change()` |
| **`target_future_vol_7d`** | std of `log_return` over the **next** 7 days (computed via `shift(-1).rolling(7).std().shift(-6)`, i.e., strictly future information — this is the label, not a feature) |

**Post-processing:**
- Drops rows with `NaN`/`inf` in any feature or the target (start/end of each
  coin's series where rolling windows aren't fully populated).
- Derives a 3-class label `volatility_class` (Low/Medium/High) by tertiles of
  `target_future_vol_7d` computed on the retained rows — used only for the
  interpretability report, not as a training target.

**Output:** `data/featured_dataset.csv` (68,365 rows × 31 columns)

---

### 3. `src/eda.py`

Reads `featured_dataset.csv` and writes:
- `reports/summary_statistics.csv` — `.describe()` on price/volume/return/target columns
- `plots/bitcoin_price_trend.png`
- `plots/target_distribution.png`
- `plots/volatility_by_coin.png` (boxplot, top 12 coins by history length)
- `plots/correlation_heatmap.png` (engineered features vs. target)
- `plots/liquidity_vs_volatility.png` (sampled scatter, 8,000 points)

---

### 4. `src/train_model.py`

**Constants:**
- `FEATURE_COLS` — the 16 engineered columns listed above (excludes raw OHLCV
  and identifiers)
- `TARGET_COL = "target_future_vol_7d"`

**`time_based_split(df, test_frac=0.2)`**
For each coin independently: sort by date, take the first 80% of rows as
train and the last 20% as test, then concatenate across coins. This prevents
future information from any coin leaking into that same coin's training
data, while still holding out a genuinely "future" period per coin.

**Pipeline:**
1. Split into train/test via `time_based_split`.
2. Fit `StandardScaler` on `X_train` only; transform both train and test.
3. Train three baseline regressors and evaluate on the test set:
   `LinearRegression`, `RandomForestRegressor(n_estimators=120, max_depth=10)`,
   `GradientBoostingRegressor(n_estimators=120, max_depth=3, lr=0.05)`.
4. Hyperparameter search: `RandomizedSearchCV` over
   `n_estimators ∈ {100,150,200}`, `max_depth ∈ {8,12,None}`,
   `min_samples_leaf ∈ {2,4,8}`, `max_features ∈ {"sqrt", 0.7}`, using
   `GroupKFold(n_splits=3)` grouped by `crypto_name` (so no coin appears in
   both the tuning-fold's train and validation split) on a 15,000-row
   subsample of the training set (kept small so tuning completes quickly on
   limited compute; the winning hyperparameters are then refit on the FULL
   training set).
5. Depth/estimator count of the final refit model is capped
   (`max_depth ≤ 15`, `n_estimators ≤ 150`) to keep the serialized model a
   reasonable size for local deployment.
6. Evaluate the tuned model: RMSE, MAE, R² (regression) + derive
   Low/Medium/High classes from train-set tertiles and report accuracy /
   macro-F1 / per-class precision-recall.
7. Persist: `models/volatility_model.pkl`, `models/scaler.pkl`,
   `models/feature_columns.json`, `models/class_thresholds.json`,
   plus `reports/model_comparison.csv`, `reports/feature_importance.csv`,
   `reports/classification_report.txt`.

---

### 5. `app/streamlit_app.py`

**Cached loaders:**
- `load_artifacts()` — loads model, scaler, feature column order, and class
  thresholds (`@st.cache_resource`).
- `load_data()` — loads `featured_dataset.csv` for the historical-explorer
  tab (`@st.cache_data`).

**Tab 1 — Explore historical predictions:**
User picks a coin and a date (via slider); the app looks up the nearest row,
builds the feature vector in the exact order the scaler/model expect,
predicts, and shows predicted vs. actual 7-day forward volatility plus the
predicted Low/Medium/High class and a price chart for context.

**Tab 2 — Manual feature input:**
User enters values for each of the 16 features directly (pre-filled with
dataset medians as sensible defaults); on submit, the app scales the input
and returns a prediction + class label. This supports "what-if" scenario
testing without needing a specific historical row.
