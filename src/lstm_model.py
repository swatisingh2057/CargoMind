
from pathlib import Path
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
)

MODEL_NAME = "LSTM"
WINDOW = 30
DEFAULT_EPOCHS = 30
BATCH_SIZE = 32


def _prepare_bdi(df):
    """Standardize the date and BDI columns and validate observations."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    data = df.copy()
    lower_names = {str(col).strip().lower(): col for col in data.columns}

    date_col = lower_names.get("date")
    target_col = (
        lower_names.get("bdi")
        or lower_names.get("baltic_dry_index")
    )

    if date_col is None or target_col is None:
        raise ValueError(
            "DataFrame must contain a date column and a BDI column "
            "named 'bdi' or 'baltic_dry_index'."
        )

    data = data[[date_col, target_col]].copy()
    data.columns = ["date", "bdi"]
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["bdi"] = pd.to_numeric(data["bdi"], errors="coerce")
    data = data.dropna(subset=["date", "bdi"])
    data = data.sort_values("date").reset_index(drop=True)

    if data.empty:
        raise ValueError("No valid BDI observations were found.")

    if data["date"].duplicated().any():
        raise ValueError("Duplicate dates found in the BDI data.")

    values = data["bdi"].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("BDI values must be finite.")

    if (values < 0).any():
        raise ValueError("BDI values must not be negative.")

    if len(data) <= WINDOW + 10:
        raise ValueError("Not enough observations for LSTM training.")

    return data


def _build_model():
    """Create a small LSTM suitable for a univariate time series."""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW, 1)),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mean_squared_error",
    )
    return model


def _make_training_sequences(scaled_values):
    """Create sequences using observations before each target."""
    X, y = [], []

    for i in range(WINDOW, len(scaled_values)):
        X.append(scaled_values[i - WINDOW:i])
        y.append(scaled_values[i])

    X = np.asarray(X, dtype=np.float32).reshape(-1, WINDOW, 1)
    y = np.asarray(y, dtype=np.float32)

    return X, y


def _fit_model(train_values, epochs=DEFAULT_EPOCHS):
    """Fit the scaler and LSTM using training observations only."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(
        np.asarray(train_values, dtype=float).reshape(-1, 1)
    ).ravel()

    X_train, y_train = _make_training_sequences(scaled)

    if len(X_train) == 0:
        raise ValueError("Not enough training observations.")

    model = _build_model()

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    fit_kwargs = {
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "shuffle": False,
        "verbose": 0,
    }

    # Keep the final part of the training sequence as a validation segment.
    if len(X_train) >= 50:
        fit_kwargs["validation_split"] = 0.1
        fit_kwargs["callbacks"] = [early_stopping]

    model.fit(X_train, y_train, **fit_kwargs)

    return model, scaler


def evaluate_lstm(df, test_fraction=0.20, epochs=DEFAULT_EPOCHS):
    """
    Chronological holdout evaluation.

    For each test date, the input window contains the preceding 30
    observed values. Earlier test observations may be used as lags for
    later test dates, matching a rolling one-step evaluation.
    """
    data = _prepare_bdi(df)

    if not 0.05 <= test_fraction <= 0.40:
        raise ValueError("test_fraction must be between 0.05 and 0.40.")

    values = data["bdi"].to_numpy(dtype=float)
    dates = data["date"]

    split_idx = int(len(data) * (1 - test_fraction))

    if split_idx <= WINDOW + 10 or split_idx >= len(data):
        raise ValueError("Invalid chronological train/test split.")

    train_values = values[:split_idx]
    test_values = values[split_idx:]

    model, scaler = _fit_model(train_values, epochs=epochs)

    # Use the training scaler for both training and test observations.
    scaled_all = scaler.transform(values.reshape(-1, 1)).ravel()

    X_test = []
    for i in range(split_idx, len(values)):
        X_test.append(scaled_all[i - WINDOW:i])

    X_test = np.asarray(X_test, dtype=np.float32).reshape(
        -1, WINDOW, 1
    )

    predicted_scaled = model.predict(X_test, verbose=0).reshape(-1, 1)
    predictions = scaler.inverse_transform(predicted_scaled).ravel()
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(test_values, predictions)
    rmse = np.sqrt(mean_squared_error(test_values, predictions))
    mape = mean_absolute_percentage_error(
        test_values, predictions
    ) * 100
    r2 = r2_score(test_values, predictions)

    return {
        "Model": MODEL_NAME,
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape),
        "R2": float(r2),
        "train_rows": int(len(train_values) - WINDOW),
        "test_rows": int(len(test_values)),
        "train_end": str(dates.iloc[split_idx - 1].date()),
        "test_start": str(dates.iloc[split_idx].date()),
        "test_end": str(dates.iloc[-1].date()),
    }


def forecast_lstm(df, horizon=7, epochs=DEFAULT_EPOCHS):
    """
    Train on all available observations and recursively forecast
    the requested number of weekday steps.
    """
    data = _prepare_bdi(df)

    if not isinstance(horizon, (int, np.integer)):
        raise ValueError("horizon must be an integer.")

    if not 1 <= horizon <= 60:
        raise ValueError("horizon must be between 1 and 60.")

    values = data["bdi"].to_numpy(dtype=float)
    model, scaler = _fit_model(values, epochs=epochs)

    scaled_history = scaler.transform(
        values.reshape(-1, 1)
    ).ravel().tolist()

    forecast_values = []

    for _ in range(horizon):
        window_values = np.asarray(
            scaled_history[-WINDOW:], dtype=np.float32
        ).reshape(1, WINDOW, 1)

        next_scaled = float(
            model.predict(window_values, verbose=0)[0, 0]
        )

        next_value = float(
            scaler.inverse_transform([[next_scaled]])[0, 0]
        )
        next_value = max(0.0, next_value)

        forecast_values.append(next_value)

        # Feed the prediction back into the next input window.
        scaled_next = float(
            scaler.transform([[next_value]])[0, 0]
        )
        scaled_history.append(scaled_next)

    last_date = data["date"].iloc[-1]
    forecast_dates = pd.bdate_range(
        start=last_date + pd.offsets.BDay(1),
        periods=horizon,
    )

    return pd.DataFrame({
        "date": forecast_dates,
        "forecast_bdi": forecast_values,
        "model": MODEL_NAME,
        "horizon_observations": np.arange(1, horizon + 1),
    })
