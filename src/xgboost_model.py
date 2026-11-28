
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


MODEL_NAME = "XGBoost"

LAGS = 30
ROLLING_WINDOWS = (7, 30)


def _prepare_bdi(df):
    """Validate and standardize the historical BDI series."""
    data = df.copy()

    if "bdi" in data.columns:
        value_col = "bdi"
    elif "baltic_dry_index" in data.columns:
        value_col = "baltic_dry_index"
    else:
        raise ValueError(
            "Expected a 'bdi' or 'baltic_dry_index' column."
        )

    if "date" not in data.columns:
        raise ValueError("The dataset must contain a date column.")

    data = data[["date", value_col]].rename(
        columns={value_col: "bdi"}
    )
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["bdi"] = pd.to_numeric(data["bdi"], errors="coerce")

    if data[["date", "bdi"]].isna().any().any():
        raise ValueError("Dates and BDI values must not be missing.")

    if not np.isfinite(data["bdi"]).all():
        raise ValueError("BDI values must be finite.")

    if (data["bdi"] < 0).any():
        raise ValueError("BDI values cannot be negative.")

    data = data.sort_values("date").reset_index(drop=True)

    if data["date"].duplicated().any():
        raise ValueError("Duplicate dates must be resolved first.")

    if len(data) <= LAGS + 20:
        raise ValueError("Not enough observations for XGBoost.")

    return data


def _make_features(values):
    """Build features using only values available before each target."""
    values = np.asarray(values, dtype=float)

    if len(values) < LAGS:
        raise ValueError("At least 30 previous observations are required.")

    row = {}

    for lag in range(1, LAGS + 1):
        row[f"lag_{lag}"] = values[-lag]

    for window in ROLLING_WINDOWS:
        row[f"rolling_mean_{window}"] = float(
            np.mean(values[-window:])
        )

    return row


def _training_frame(data):
    """Create supervised learning rows without using future values."""
    values = data["bdi"].to_numpy(dtype=float)
    rows = []

    for i in range(LAGS, len(values)):
        features = _make_features(values[:i])
        features["target"] = values[i]
        features["date"] = data["date"].iloc[i]
        rows.append(features)

    return pd.DataFrame(rows)


def _new_model():
    """Use fixed settings for reproducible baseline comparison."""
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=400,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
    )


def evaluate_xgboost(df, test_fraction=0.20):
    """
    Chronological train/test evaluation with rolling one-step predictions.

    Each test prediction uses the actual previously observed BDI values.
    """
    if not 0.05 <= test_fraction <= 0.40:
        raise ValueError("test_fraction must be between 0.05 and 0.40.")

    data = _prepare_bdi(df)
    supervised = _training_frame(data)

    split = int(len(supervised) * (1 - test_fraction))

    if split < 50 or split >= len(supervised):
        raise ValueError("Insufficient training or test observations.")

    feature_cols = [
        c for c in supervised.columns
        if c not in ("target", "date")
    ]

    train = supervised.iloc[:split]
    test = supervised.iloc[split:]

    model = _new_model()
    model.fit(train[feature_cols], train["target"])

    predictions = model.predict(test[feature_cols])
    actual = test["target"].to_numpy(dtype=float)

    mae = mean_absolute_error(actual, predictions)
    rmse = float(np.sqrt(mean_squared_error(actual, predictions)))
    nonzero = actual != 0

    mape = (
        float(np.mean(
            np.abs((actual[nonzero] - predictions[nonzero])
                   / actual[nonzero])
        ) * 100)
        if nonzero.any()
        else float("nan")
    )

    return {
        "model": MODEL_NAME,
        "MAE": float(mae),
        "RMSE": rmse,
        "MAPE": mape,
        "R2": float(r2_score(actual, predictions)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_end": str(train["date"].iloc[-1].date()),
        "test_start": str(test["date"].iloc[0].date()),
        "test_end": str(test["date"].iloc[-1].date()),
    }


def forecast_xgboost(df, horizon=7):
    """
    Recursively forecast future BDI values.

    Forecast dates are approximate weekdays, not official BDI publication dates.
    """
    if not isinstance(horizon, int) or not 1 <= horizon <= 60:
        raise ValueError("horizon must be an integer between 1 and 60.")

    data = _prepare_bdi(df)
    supervised = _training_frame(data)

    feature_cols = [
        c for c in supervised.columns
        if c not in ("target", "date")
    ]

    model = _new_model()
    model.fit(supervised[feature_cols], supervised["target"])

    history = data["bdi"].astype(float).tolist()
    forecasts = []

    for step in range(1, horizon + 1):
        feature_row = pd.DataFrame([_make_features(history)])
        prediction = float(model.predict(feature_row[feature_cols])[0])

        # BDI cannot be negative; avoid invalid negative index forecasts.
        prediction = max(0.0, prediction)
        forecasts.append(prediction)
        history.append(prediction)

    last_date = data["date"].iloc[-1]
    dates = pd.bdate_range(
        start=last_date + pd.offsets.BDay(1),
        periods=horizon,
    )

    return pd.DataFrame({
        "date": dates,
        "forecast_bdi": forecasts,
        "model": MODEL_NAME,
        "horizon_observations": range(1, horizon + 1),
    })
