# Exploratory Data Analysis (EDA) Report
## Cryptocurrency Volatility Forecasting

### 1. Dataset Overview

- **Raw records:** 72,946 daily rows across 56 cryptocurrencies (2013-05-05 to 2022-10-23)
- **After cleaning:** 72,781 rows retained after removing zero/negative prices and
  inconsistent OHLC rows; **53 coins** retained after dropping those with fewer
  than 200 days of history (too short for reliable rolling-window features)
- **After feature engineering + target construction:** 68,365 rows (rows lost
  are the first/last ~30 days of each coin's history, needed to seed rolling
  windows and the forward-looking target)

No missing values were present in the raw numeric columns, but the data still
required cleaning: a handful of zero/near-zero open or close prices (which
would make log-returns undefined), a few duplicate (coin, date) rows, and
inconsistent high/low pairs.

### 2. Summary Statistics (post cleaning)

| Metric | close | volume | marketCap | log_return | target (7d fwd vol) |
|---|---|---|---|---|---|
| mean | 902.08 | 2.34B | 15.6B | 0.0011 | 0.0546 |
| std | 5384.25 | 9.91B | 77.3B | 0.0772 | 0.0526 |
| min | 5.9e-06 | 0.11 | 251,600 | -8.52 | 0.0 |
| 50% (median) | 1.47 | 131.3M | 1.46B | 0.0 | 0.0462 |
| max | 67,566.83 | 350.97B | 1.27T | 1.52 | 3.20 |

The extreme range in price/volume/market-cap (from fractions of a cent for
small tokens to tens of thousands of dollars for Bitcoin) is exactly why
features were built as **ratios and rolling statistics** rather than raw
levels — this makes the feature space comparable across coins of very
different scale.

### 3. Key Visualizations

**Bitcoin closing price over time** — shows the well-known multi-cycle
bull/bear pattern (2013, 2017, 2021 peaks).
![Bitcoin price trend](plots/bitcoin_price_trend.png)

**Distribution of the target variable** (7-day forward realized volatility)
— right-skewed, most coin-days sit in a "normal" volatility band with a long
tail of turbulent periods.
![Target distribution](plots/target_distribution.png)

**Forward volatility by coin** (top 12 coins by history length) — confirms
that volatility is coin-dependent: stablecoin-adjacent assets sit lower,
newer/smaller-cap alt-coins sit higher and more dispersed.
![Volatility by coin](plots/volatility_by_coin.png)

**Feature correlation heatmap** — past rolling volatility (`ret_std_7d/14d/30d`)
and Bollinger Band width are the features most correlated with the future
volatility target, consistent with the well-known "volatility clustering"
phenomenon in financial markets (volatile periods tend to be followed by
more volatile periods).
![Correlation heatmap](plots/correlation_heatmap.png)

**Liquidity ratio vs. future volatility** — a weak positive relationship: coins
with a higher volume/market-cap ratio (more actively traded relative to their
size) tend to see slightly higher subsequent volatility.
![Liquidity vs volatility](plots/liquidity_vs_volatility.png)

### 4. Takeaways for Modeling

1. **Volatility clustering is the dominant signal** — recent realized
   volatility (7/14/30-day rolling std of returns) is the strongest predictor
   of near-future volatility.
2. **Bollinger Band width and ATR** (range-based indicators) add complementary
   information beyond simple return-based volatility.
3. **Liquidity features (volume/marketCap) and market-cap growth** contribute
   modestly but consistently.
4. The target is **noisy** (financial volatility is famously hard to forecast
   precisely) — this sets realistic expectations for the achievable R² and
   motivates reporting a classification (Low/Medium/High) view alongside the
   regression metrics for practical interpretability.
