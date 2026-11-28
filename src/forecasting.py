
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from statsmodels.tsa.ar_model import AutoReg


LAGS = [1, 2, 3, 7, 14, 30]
AR_ORDER = 30


def prepare_data(df):
    """Standardize column names and validate the BDI time series."""
    out = df.copy()

    if "date" not in out.columns:
        raise ValueError("Dataset must contain a 'date' column.")

    if "bdi" not in out.columns:
        if "baltic_dry_index" in out.columns:
            out = out.rename(columns={"baltic_dry_index": "bdi"})
        else:
            raise ValueError(
                "Dataset must contain 'bdi' or 'baltic_dry_index'."
            )

    out["date"] = pd.to_datetime(out["date"], errors="raise")
    out["bdi"] = pd.to_numeric(out["bdi"], errors="raise")
    out = out[["date", "bdi"]].sort_values("date").reset_index(drop=True)

    if out["date"].duplicated().any():
        raise ValueError("Duplicate dates found in the BDI dataset.")

    if out["bdi"].isna().any() or not np.isfinite(out["bdi"]).all():
        raise ValueError("BDI values contain missing or invalid numbers.")

    if (out["bdi"] < 0).any():
        raise ValueError("BDI values must be non-negative.")

    if len(out) <= AR_ORDER + 1:
        raise ValueError("Not enough observations to train AutoReg.")

    return out


def add_features(df):
    """Build lag and rolling features using past BDI observations only."""
    out = prepare_data(df)

    for lag in LAGS:
        out[f"lag_{lag}"] = out["bdi"].shift(lag)

    out["rolling_7"] = out["bdi"].shift(1).rolling(7).mean()
    out["rolling_30"] = out["bdi"].shift(1).rolling(30).mean()

    return out.dropna().reset_index(drop=True)


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mape = np.mean(
        np.abs(
            (y_true - y_pred)
            / np.where(y_true == 0, np.nan, y_true)
        )
    ) * 100

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE (%)": mape,
        "R²": r2_score(y_true, y_pred),
    }


def evaluate_models(df, test_fraction=0.20):
    """
    Compare models using rolling one-step-ahead evaluation.

    At each test step, the actual BDI value from the preceding
    observation is available to predict the next observation.
    """
    raw = prepare_data(df)

    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    split = int(len(raw) * (1 - test_fraction))

    if split <= AR_ORDER or split >= len(raw):
        raise ValueError("Insufficient observations for this split.")

    features = add_features(raw)
    split_date = raw["date"].iloc[split]

    train_feat = features[features["date"] < split_date]
    test_feat = features[features["date"] >= split_date]

    if train_feat.empty or test_feat.empty:
        raise ValueError("Unable to construct train/test feature sets.")

    feature_cols = [
        c for c in features.columns
        if c.startswith("lag_") or c.startswith("rolling_")
    ]

    test_dates = raw["date"].iloc[split:].reset_index(drop=True)
    actual = raw["bdi"].iloc[split:].to_numpy(dtype=float)

    # Naive baseline: previous actual observation
    naive_preds = raw["bdi"].iloc[split - 1:-1].to_numpy(dtype=float)

    rows = [
        {
            "Model": "Naive (previous observation)",
            **metrics(actual, naive_preds),
        }
    ]

    # AutoReg: rolling one-step prediction
    history = raw["bdi"].iloc[:split].astype(float).tolist()
    ar_preds = []

    for actual_value in actual:
        ar_model = AutoReg(
            history,
            lags=AR_ORDER,
            trend="ct",
        ).fit()

        pred = float(np.asarray(ar_model.forecast(steps=1))[0])
        ar_preds.append(pred)

        # The next observation becomes known after its prediction.
        history.append(float(actual_value))

    rows.append({
        "Model": "AutoReg (30 lags)",
        **metrics(actual, ar_preds),
    })

    # Random Forest: features use prior actual BDI observations
    rf = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=3,
        n_jobs=-1,
    )

    rf.fit(train_feat[feature_cols], train_feat["bdi"])
    rf_preds = rf.predict(test_feat[feature_cols])

    rows.append({
        "Model": "Random Forest (lag features)",
        **metrics(actual, rf_preds),
    })

    results = pd.DataFrame(rows)
    predictions = pd.DataFrame({
        "date": test_dates,
        "actual_bdi": actual,
        "naive_prediction": naive_preds,
        "autoreg_prediction": ar_preds,
        "random_forest_prediction": rf_preds,
    })

    return results, features, (train_feat, test_feat, feature_cols)


def forecast_future(df, model_name="AutoReg (30 lags)", horizon=7):
    """
    Forecast future BDI observations.

    Supported models:
      - AutoReg (30 lags)
      - Naive (previous observation)
      - Random Forest (lag features)

    Forecast dates are estimated weekdays, not an official BDI calendar.
    """
    raw = prepare_data(df)

    if not isinstance(horizon, (int, np.integer)) or horizon < 1 or horizon > 60:
        raise ValueError("Choose a horizon of 1 to 60 observations.")


    last_date = raw["date"].iloc[-1]
    dates = pd.bdate_range(
        start=last_date + pd.offsets.BDay(1),
        periods=horizon,
    )

    values = raw["bdi"].astype(float).tolist()

    if model_name == "Naive (previous observation)":
        preds = [values[-1]] * horizon

    elif model_name == "AutoReg (30 lags)":
        model = AutoReg(
            values,
            lags=AR_ORDER,
            trend="ct",
        ).fit()

        preds = np.asarray(
            model.forecast(steps=horizon),
            dtype=float,
        ).tolist()

    elif model_name == "Random Forest (lag features)":
        features = add_features(raw)

        feature_cols = [
            c for c in features.columns
            if c.startswith("lag_") or c.startswith("rolling_")
        ]

        rf = RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            min_samples_leaf=3,
            n_jobs=-1,
        )
        rf.fit(features[feature_cols], features["bdi"])

        preds = []

        for next_date in dates:
            work = pd.DataFrame({
                "date": list(raw["date"]) + list(dates[:len(preds)]),
                "bdi": values,
            })

            latest_features = add_features(work)[feature_cols].iloc[-1:]
            pred = float(rf.predict(latest_features)[0])
            pred = max(pred, 0.0)

            preds.append(pred)
            values.append(pred)

    else:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            "Choose AutoReg (30 lags), "
            "Naive (previous observation), or "
            "Random Forest (lag features)."
        )

    preds = np.maximum(np.asarray(preds, dtype=float), 0)

    return pd.DataFrame({
        "date": dates,
        "forecast_bdi": preds,
        "model": model_name,
        "horizon_observations": np.arange(1, horizon + 1),
    })


def latest_summary(df):
    raw = prepare_data(df)

    latest = raw.iloc[-1]
    previous = raw.iloc[-2]

    change = float(latest["bdi"] - previous["bdi"])
    pct = (
        change / previous["bdi"] * 100
        if previous["bdi"] != 0
        else 0.0
    )

    return latest["date"], float(latest["bdi"]), change, pct
