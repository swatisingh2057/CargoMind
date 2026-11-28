
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.ar_model import AutoReg


# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "freight_model_dataset.csv"
OUTPUT_DIR = ROOT / "data" / "processed"

TARGET = "baltic_dry_index"
LAGS = [1, 2, 3, 7, 14, 30]
AR_ORDER = 30

# Start with 60% of observations, then evaluate the
# following periods using expanding training windows.
INITIAL_TRAIN_FRACTION = 0.60
N_FOLDS = 4

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found. Run python preprocess_data.py first."
    )

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

if df[TARGET].isna().any():
    raise ValueError("The BDI target contains missing values.")

y = df[TARGET].astype(float).reset_index(drop=True)

initial_train_size = int(len(df) * INITIAL_TRAIN_FRACTION)
remaining = len(df) - initial_train_size
fold_size = remaining // N_FOLDS

if initial_train_size <= max(AR_ORDER, max(LAGS)):
    raise ValueError("Initial training window is too small.")

if fold_size < 30:
    raise ValueError("Validation folds are too small.")

print("Dataset rows:", len(df))
print("Initial training rows:", initial_train_size)
print("Validation folds:", N_FOLDS)
print("Approximate rows per fold:", fold_size)


# --------------------------------------------------
# 2. Build BDI lag features
# --------------------------------------------------

feature_df = pd.DataFrame({
    "date": df["date"],
    TARGET: y,
})

for lag in LAGS:
    feature_df[f"bdi_lag_{lag}"] = y.shift(lag)

feature_cols = [f"bdi_lag_{lag}" for lag in LAGS]


# --------------------------------------------------
# 3. Metric function
# --------------------------------------------------

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAPE_percent": (
            np.mean(np.abs((actual - predicted) / actual)) * 100
            if np.all(actual != 0)
            else np.nan
        ),
        "R2": r2_score(actual, predicted),
    }


# --------------------------------------------------
# 4. Expanding-window validation
# --------------------------------------------------

fold_results = []
all_predictions = []

for fold in range(N_FOLDS):
    test_start = initial_train_size + fold * fold_size

    # The final fold includes any remaining observations.
    test_end = (
        initial_train_size + (fold + 1) * fold_size
        if fold < N_FOLDS - 1
        else len(df)
    )

    if test_start >= len(df) or test_end <= test_start:
        continue

    # Only observations before this fold are training data.
    train_end = test_start
    train_y = y.iloc[:train_end]
    test_y = y.iloc[test_start:test_end]

    print(
        f"\nFold {fold + 1}: train through "
        f"{df.loc[train_end - 1, 'date'].date()}, "
        f"test {df.loc[test_start, 'date'].date()} to "
        f"{df.loc[test_end - 1, 'date'].date()}"
    )

    # ---- Naive baseline ----
    naive_preds = y.iloc[test_start - 1:test_end - 1].to_numpy()

    # ---- AutoReg: rolling one-step-ahead ----
    history = train_y.tolist()
    ar_preds = []

    for actual_value in test_y.to_numpy():
        ar_model = AutoReg(
            history,
            lags=AR_ORDER,
            trend="ct",
        ).fit()

        next_prediction = float(
            np.asarray(ar_model.forecast(steps=1))[0]
        )

        ar_preds.append(next_prediction)
        history.append(float(actual_value))

    ar_preds = np.asarray(ar_preds, dtype=float)

    # ---- Random Forest: rolling one-step-ahead ----
    # Train once per fold, using only rows before test_start.
    available_train = feature_df.iloc[:test_start].dropna(
        subset=feature_cols
    )

    X_train = available_train[feature_cols]
    y_train = available_train[TARGET]

    rf_model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    # Each test row's lag features contain only prior BDI values.
    X_test = feature_df.iloc[test_start:test_end][feature_cols]
    rf_preds = rf_model.predict(X_test)

    model_predictions = {
        "Naive Previous Observation": naive_preds,
        "AutoReg (30 lags)": ar_preds,
        "Random Forest (BDI lags only)": rf_preds,
    }

    actual_values = test_y.to_numpy()

    for model_name, preds in model_predictions.items():
        metrics = calculate_metrics(actual_values, preds)

        fold_results.append({
            "fold": fold + 1,
            "model": model_name,
            "train_rows": train_end,
            "test_rows": len(test_y),
            "test_start": df.loc[test_start, "date"],
            "test_end": df.loc[test_end - 1, "date"],
            **metrics,
        })

        for i, pred in enumerate(preds):
            all_predictions.append({
                "fold": fold + 1,
                "date": df.loc[test_start + i, "date"],
                "model": model_name,
                "actual_bdi": actual_values[i],
                "predicted_bdi": float(pred),
            })


# --------------------------------------------------
# 5. Save fold-level and overall results
# --------------------------------------------------

fold_df = pd.DataFrame(fold_results)
predictions_df = pd.DataFrame(all_predictions)

fold_path = OUTPUT_DIR / "walk_forward_fold_results.csv"
predictions_path = OUTPUT_DIR / "walk_forward_predictions.csv"
summary_path = OUTPUT_DIR / "walk_forward_summary.csv"

fold_df.to_csv(fold_path, index=False)
predictions_df.to_csv(predictions_path, index=False)

# Overall metrics are calculated from all out-of-sample
# predictions pooled together, not by averaging R2 values.
summary_rows = []

for model_name, group in predictions_df.groupby("model"):
    summary_rows.append({
        "model": model_name,
        **calculate_metrics(
            group["actual_bdi"],
            group["predicted_bdi"],
        ),
    })

summary_df = pd.DataFrame(summary_rows).sort_values("MAE")
summary_df.to_csv(summary_path, index=False)

print("\nFOLD-LEVEL RESULTS")
print(
    fold_df[
        ["fold", "model", "MAE", "RMSE", "MAPE_percent", "R2"]
    ].round(3).to_string(index=False)
)

print("\nOVERALL WALK-FORWARD RESULTS")
print(summary_df.round(3).to_string(index=False))

print("\nSaved fold results:", fold_path)
print("Saved predictions:", predictions_path)
print("Saved overall summary:", summary_path)
print("\nWalk-forward validation completed.")