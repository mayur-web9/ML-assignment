# Pipeline Architecture
## Cryptocurrency Volatility Forecasting

### End-to-end data flow

```
 dataset.csv (raw)
        │
        ▼
┌──────────────────────┐
│ preprocessing.py       │   clean types, fill/drop missing values,
│                        │   drop invalid OHLC rows & short-history coins
└──────────┬────────────┘
           ▼
  clean_dataset.csv (72,781 rows, 53 coins)
           │
           ▼
┌──────────────────────┐
│ feature_engineering.py│   per-coin rolling stats, technical
│                        │   indicators, liquidity ratios,
│                        │   + forward-looking target construction
└──────────┬────────────┘
           ▼
  featured_dataset.csv (68,365 rows, 16 features + target)
           │
     ┌─────┴──────┐
     ▼            ▼
┌─────────┐  ┌───────────────────┐
│ eda.py   │  │ train_model.py      │
│ (plots + │  │  1. time-based split │
│ summary  │  │  2. scale features    │
│ stats)   │  │  3. train & compare   │
└─────────┘  │     baseline models    │
             │  4. tune best model     │
             │     (GroupKFold search) │
             │  5. evaluate on test     │
             │  6. persist artifacts     │
             └──────────┬───────────────┘
                        ▼
        models/volatility_model.pkl
        models/scaler.pkl
        models/feature_columns.json
        models/class_thresholds.json
                        │
                        ▼
            ┌───────────────────────┐
            │ app/streamlit_app.py    │
            │  local interactive UI    │
            │  (historical + manual     │
            │   what-if predictions)    │
            └───────────────────────┘
```

### Stage-by-stage contract

| Stage | Reads | Writes | Can be re-run independently? |
|---|---|---|---|
| Preprocessing | `data/dataset.csv` | `data/clean_dataset.csv` | Yes — only depends on the raw file |
| Feature Engineering | `data/clean_dataset.csv` | `data/featured_dataset.csv` | Yes — only depends on the cleaned file |
| EDA | `data/featured_dataset.csv` | `plots/*.png`, `reports/summary_statistics.csv` | Yes |
| Model Training | `data/featured_dataset.csv` | `models/*.pkl`, `models/*.json`, `reports/*.csv`, `reports/classification_report.txt` | Yes |
| Streamlit App | `models/*`, `data/featured_dataset.csv` | (interactive, no file output) | Yes, once models exist |

### Why this ordering

1. **Preprocessing before feature engineering** — rolling-window features and
   log-returns are undefined/meaningless on dirty data (zero prices, gaps),
   so cleaning must happen first.
2. **Feature engineering before EDA/training** — both EDA and modeling need
   the same engineered feature set and target definition; computing it once
   and caching to disk avoids recomputation and guarantees EDA and training
   see identical data.
3. **Chronological split inside training, not earlier** — the split is a
   modeling concern (it must be redone if `test_frac` or the target
   definition changes), so it lives inside `train_model.py` rather than as
   a separate persisted train/test file.
4. **Deployment last** — the Streamlit app is a thin consumer of whatever
   artifacts training produced; it has no independent data-processing logic,
   which keeps the "single source of truth" for feature computation in the
   pipeline scripts, not duplicated in the app.

### Extending the pipeline

- **New coins/dates:** drop the updated CSV in `data/dataset.csv` and re-run
  all four stages in order.
- **Different forecast horizon** (e.g., 14-day instead of 7-day volatility):
  change `FUTURE_WINDOW` in `feature_engineering.py` and re-run from that
  stage onward.
- **New model family:** add it to the comparison loop in `train_model.py`;
  the persisted-artifact contract (`volatility_model.pkl` + `scaler.pkl` +
  `feature_columns.json`) is model-agnostic, so the Streamlit app needs no
  changes as long as the new model exposes `.predict()`.
