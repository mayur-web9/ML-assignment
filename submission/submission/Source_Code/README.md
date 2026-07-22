# Cryptocurrency Volatility Forecasting

Predicts short-term (7-day) forward realized volatility for 53 cryptocurrencies
using historical OHLCV + market-cap data, engineered technical/liquidity
features, and a tuned Random Forest regressor.

## Project layout

```
project/
├── data/
│   ├── clean_dataset.csv        # after preprocessing.py
│   └── featured_dataset.csv     # after feature_engineering.py
├── src/
│   ├── preprocessing.py         # cleaning, missing values, consistency checks
│   ├── feature_engineering.py   # technical indicators + target construction
│   ├── eda.py                   # exploratory analysis + plots
│   └── train_model.py           # training, tuning, evaluation, saving
├── app/
│   └── streamlit_app.py         # local deployment / demo UI
├── models/
│   ├── volatility_model.pkl     # trained Random Forest regressor
│   ├── scaler.pkl               # StandardScaler fit on training features
│   ├── feature_columns.json     # exact feature order the model expects
│   └── class_thresholds.json    # tertile cut points for Low/Medium/High
├── plots/                       # PNG charts produced by eda.py
├── reports/
│   ├── summary_statistics.csv
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── classification_report.txt
│   ├── EDA_Report.md
│   ├── HLD.md
│   ├── LLD.md
│   ├── Pipeline_Architecture.md
│   └── Final_Report.md
└── requirements.txt
```

## How to reproduce

```bash
pip install -r requirements.txt

# 1. Clean the raw data
python src/preprocessing.py

# 2. Engineer features + target
python src/feature_engineering.py

# 3. Exploratory analysis (writes plots/ and reports/summary_statistics.csv)
python src/eda.py

# 4. Train, tune, evaluate, and save the model
python src/train_model.py

# 5. Launch the local demo app
streamlit run app/streamlit_app.py
```

## What the model predicts

The target is **future 7-day realized volatility**: the standard deviation of
daily log-returns over the 7 trading days *following* a given date. This is a
continuous regression target (evaluated with RMSE / MAE / R²), with an
additional Low/Medium/High classification view (tertile cut points) for
easier business interpretation.

See `reports/Final_Report.md` for full results and discussion.
