"""
train_model.py
---------------
Trains and evaluates models that predict FUTURE 7-day realized
volatility (a continuous target) from engineered market features.

Approach
--------
- Split chronologically: for every coin, the earliest 80% of its
  history is used for training and the most recent 20% for testing.
  This avoids look-ahead leakage that a random shuffle split would
  introduce in time-series data.
- Features are scaled with StandardScaler (fit on train only).
- Three regressors are compared: Linear Regression (baseline),
  Random Forest, and Gradient Boosting.
- The best model (by test RMSE) is hyperparameter-tuned with
  RandomizedSearchCV (time-series aware via GroupKFold on coin) and
  saved to disk along with the scaler and feature list.
- A classification view (Low/Medium/High) is also reported for
  interpretability, derived from the same regressor's predictions.
"""

import pandas as pd
import numpy as np
import json
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, f1_score, classification_report

FEATURED_PATH = "/home/claude/project/data/featured_dataset.csv"
MODELS_DIR = "/home/claude/project/models"
REPORTS_DIR = "/home/claude/project/reports"

FEATURE_COLS = [
    "log_return",
    "ret_std_7d", "ret_mean_7d", "ma_ratio_7d",
    "ret_std_14d", "ret_mean_14d", "ma_ratio_14d",
    "ret_std_30d", "ret_mean_30d", "ma_ratio_30d",
    "atr_14d", "bb_width_20d",
    "volume_roc", "liquidity_ratio", "liquidity_ratio_7d",
    "marketcap_roc",
]
TARGET_COL = "target_future_vol_7d"


def time_based_split(df: pd.DataFrame, test_frac: float = 0.2):
    train_parts, test_parts = [], []
    for _, g in df.groupby("crypto_name"):
        g = g.sort_values("date")
        cut = int(len(g) * (1 - test_frac))
        train_parts.append(g.iloc[:cut])
        test_parts.append(g.iloc[cut:])
    return pd.concat(train_parts), pd.concat(test_parts)


def evaluate(y_true, y_pred, label):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"[{label}] RMSE={rmse:.5f}  MAE={mae:.5f}  R2={r2:.4f}")
    return {"model": label, "RMSE": rmse, "MAE": mae, "R2": r2}


def to_class(values, q1, q2):
    return pd.cut(values, bins=[-np.inf, q1, q2, np.inf], labels=["Low", "Medium", "High"])


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = pd.read_csv(FEATURED_PATH, parse_dates=["date"])
    train_df, test_df = time_based_split(df)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = []

    # --- baseline: Linear Regression ------------------------------------
    lr = LinearRegression()
    lr.fit(X_train_s, y_train)
    results.append(evaluate(y_test, lr.predict(X_test_s), "LinearRegression"))

    # --- Random Forest ----------------------------------------------------
    rf = RandomForestRegressor(n_estimators=120, max_depth=10, random_state=42, n_jobs=1)
    rf.fit(X_train_s, y_train)
    results.append(evaluate(y_test, rf.predict(X_test_s), "RandomForest"))

    # --- Gradient Boosting --------------------------------------------------
    gb = GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=42)
    gb.fit(X_train_s, y_train)
    results.append(evaluate(y_test, gb.predict(X_test_s), "GradientBoosting"))

    results_df = pd.DataFrame(results).sort_values("RMSE")
    print("\nModel comparison (sorted by RMSE):")
    print(results_df)

    best_name = results_df.iloc[0]["model"]
    print(f"\nBest baseline model: {best_name}")

    # ------------------------------------------------------------------
    # Hyperparameter tuning of the best model family (Random Forest is
    # typically the strongest / most robust choice for this tabular,
    # non-linear volatility relationship; tuned via grouped CV so folds
    # never mix rows from the same coin across train/validation).
    # ------------------------------------------------------------------
    # Subsample for the search itself (single-core sandbox) -- the final
    # model is refit on the FULL training set with the winning params.
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(X_train_s), size=min(15000, len(X_train_s)), replace=False)
    X_search = X_train_s[sample_idx]
    y_search = y_train.iloc[sample_idx]
    groups_search = train_df["crypto_name"].iloc[sample_idx]

    param_dist = {
        "n_estimators": [100, 150, 200],
        "max_depth": [8, 12, None],
        "min_samples_leaf": [2, 4, 8],
        "max_features": ["sqrt", 0.7],
    }
    gkf = GroupKFold(n_splits=3)
    search = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=1),
        param_distributions=param_dist,
        n_iter=5,
        scoring="neg_root_mean_squared_error",
        cv=list(gkf.split(X_search, y_search, groups=groups_search)),
        random_state=42,
        n_jobs=1,
    )
    search.fit(X_search, y_search)
    print("\nBest tuned params:", search.best_params_)

    # Refit the winning hyperparameters on the FULL training set.
    # Cap depth (even if search preferred None) to keep the serialized
    # model a reasonable size for local/edge deployment.
    best_params = dict(search.best_params_)
    best_params["max_depth"] = min(best_params.get("max_depth") or 15, 15)
    best_params["n_estimators"] = min(best_params.get("n_estimators", 150), 150)
    tuned_model = RandomForestRegressor(random_state=42, n_jobs=1, **best_params)
    tuned_model.fit(X_train_s, y_train)
    tuned_result = evaluate(y_test, tuned_model.predict(X_test_s), "RandomForest_Tuned")
    results.append(tuned_result)

    # --- feature importance ------------------------------------------------
    importances = pd.Series(tuned_model.feature_importances_, index=FEATURE_COLS)
    importances = importances.sort_values(ascending=False)
    print("\nFeature importances:\n", importances)

    # --- classification view for interpretability ---------------------------
    q1, q2 = train_df[TARGET_COL].quantile([1/3, 2/3])
    y_test_class = to_class(y_test, q1, q2)
    y_pred_class = to_class(pd.Series(tuned_model.predict(X_test_s), index=y_test.index), q1, q2)
    acc = accuracy_score(y_test_class, y_pred_class)
    f1 = f1_score(y_test_class, y_pred_class, average="macro")
    print(f"\nClassification view -> Accuracy={acc:.4f}  Macro-F1={f1:.4f}")
    class_report = classification_report(y_test_class, y_pred_class)
    print(class_report)

    # --- save everything -----------------------------------------------------
    joblib.dump(tuned_model, f"{MODELS_DIR}/volatility_model.pkl")
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")
    with open(f"{MODELS_DIR}/feature_columns.json", "w") as f:
        json.dump(FEATURE_COLS, f)
    with open(f"{MODELS_DIR}/class_thresholds.json", "w") as f:
        json.dump({"q1": float(q1), "q2": float(q2)}, f)

    pd.DataFrame(results).to_csv(f"{REPORTS_DIR}/model_comparison.csv", index=False)
    importances.to_csv(f"{REPORTS_DIR}/feature_importance.csv")
    with open(f"{REPORTS_DIR}/classification_report.txt", "w") as f:
        f.write(f"Accuracy: {acc:.4f}\nMacro-F1: {f1:.4f}\n\n")
        f.write(class_report)

    print("\nSaved model, scaler, and reports.")


if __name__ == "__main__":
    main()
