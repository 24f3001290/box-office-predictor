# Box Office Predictor

Regression model predicting movie earnings from pre-release metadata, comparing against mean/median baselines using MAE and R², and outputting an 80% error range.

## Run

```bash
pip install -r requirements.txt
python -m src.train


```powershell
@'
from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LEAKAGE_COLS = {
    "opening_weekend",
    "worldwide_gross",
    "domestic_gross",
    "revenue",
    "roi",
    "profit",
    "user_rating",
    "num_votes",
    "oscars_won",
}

def make_synthetic_data(n: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    budget = rng.lognormal(mean=16.5, sigma=1.1, size=n)
    runtime = rng.normal(118, 18, size=n).clip(75, 210)
    genres = rng.choice(["Action", "Drama", "Comedy", "Sci-Fi", "Thriller"], size=n)
    month = rng.integers(1, 13, size=n)
    franchise = rng.choice([0, 1], size=n, p=[0.78, 0.22])
    genre_mult = {"Action": 1.25, "Sci-Fi": 1.2, "Comedy": 0.95, "Drama": 0.85, "Thriller": 1.0}
    mult = np.array([genre_mult[g] for g in genres])
    summer_boost = np.where(np.isin(month, [5, 6, 7, 11, 12]), 1.25, 1.0)
    log_revenue = (
        np.log1p(budget) * 1.03
        + 0.45 * franchise
        + 0.002 * (runtime - 118)
        + np.log(mult * summer_boost)
        + rng.normal(0, 0.45, size=n)
    )
    revenue = np.expm1(np.clip(log_revenue, 12, 24))
    return pd.DataFrame({
        "budget": budget,
        "runtime_min": runtime,
        "release_month": month,
        "is_franchise": franchise,
        "genre": genres,
        "revenue": revenue,
    })

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--target", type=str, default="revenue")
    parser.add_argument("--out", type=Path, default=Path("artifacts/box_office_model.joblib"))
    args = parser.parse_args()

    df = pd.read_csv(args.data) if (args.data and args.data.exists()) else make_synthetic_data()
    drop_cols = [c for c in LEAKAGE_COLS if c in df.columns and c != args.target]
    X = df.drop(columns=[args.target] + drop_cols)
    y = df[args.target].astype(float).to_numpy()

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    mean_base = DummyRegressor(strategy="mean").fit(X_train, y_train)
    median_base = DummyRegressor(strategy="median").fit(X_train, y_train)
    print("Mean baseline  :", evaluate(y_test, mean_base.predict(X_test)))
    print("Median baseline:", evaluate(y_test, median_base.predict(X_test)))

    if "budget" in X_train.columns:
        corr = np.corrcoef(np.log1p(X_train["budget"].fillna(0)), np.log1p(y_train))[0, 1]
        print(f"log1p(budget) vs log1p(target) corr: {corr:.3f}")

    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    model = Pipeline([("prep", prep), ("reg", Ridge(alpha=5.0))])

    y_train_log = np.log1p(np.clip(y_train, 0, None))
    model.fit(X_train, y_train_log)

    train_log_pred = np.clip(model.predict(X_train), 0, 24)
    test_log_pred = np.clip(model.predict(X_test), 0, 24)
    train_pred = np.expm1(train_log_pred)
    test_pred = np.expm1(test_log_pred)

    print("Model train    :", evaluate(y_train, train_pred))
    print("Model test     :", evaluate(y_test, test_pred))

    log_abs_err = np.abs(y_train_log - train_log_pred)
    log_band_p80 = float(np.quantile(log_abs_err, 0.80))

    for i in range(3):
        low = float(np.expm1(max(0.0, test_log_pred[i] - log_band_p80)))
        high = float(np.expm1(min(24.0, test_log_pred[i] + log_band_p80)))
        print(f"Row {i}: pred={test_pred[i]:,.0f} | 80% band=[{low:,.0f}, {high:,.0f}] | actual={y_test[i]:,.0f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "target": args.target, "log_band_p80": log_band_p80}, args.out)
    print(f"Saved estimator to {args.out}")

if __name__ == "__main__":
    main()
