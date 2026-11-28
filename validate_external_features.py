
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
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
INITIAL_TRAIN_FRACTION = 0.60
N_FOLDS = 4


EXTERNAL_FEATURE_GROUPS = {
    "RF - BDI lags only": [],
    "RF - BDI lags + stock indices": [
        "snp500_lag1",
        "ftse100_lag1",
    ],
    "RF - BDI lags + Brent crude": [
        "brent_crude_lag1",
    ],
}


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

# Create BDI lag features
for lag in LAGS:
    df[f"bdi_lag_{lag}"] = y.shift(lag)

lag_features = [f"bdi_lag_{lag}" for lag in LAGS]



# Create lagged external features using the previous observation
external_columns = [
    "snp500",
    "ftse100",
    "brent_crude",
]

for column in external_columns:
    if column not in df.columns:
        raise ValueError(f"Missing source column: {column}")

    df[f"{column}_lag1"] = df[column].shift(1)

# Use the feature groups defined at the top
FEATURE_GROUPS = EXTERNAL_FEATURE_GROUPS

# Verify that every feature exists before training
for columns in FEATURE_GROUPS.values():
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing external columns: {missing}")



initial_train_size = int(len(df) * INITIAL_TRAIN_FRACTION)
fold_size = (len(df) - initial_train_size) // N_FOLDS

print("Dataset rows:", len(df))
print("Initial training rows:", initial_train_size)
print("Validation folds:", N_FOLDS)


# --------------------------------------------------
# 2. Metrics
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
# 3. Expanding-window validation
# --------------------------------------------------

fold_results = []
all_predictions = []

for fold in range(N_FOLDS):
    test_start = initial_train_size + fold * fold_size
    test_end = (
        initial_train_size + (fold + 1) * fold_size
        if fold < N_FOLDS - 1
        else len(df)
    )

    if test_start >= len(df) or test_end <= test_start:
        continue

    train = df.iloc[:test_start].copy()
    test = df.iloc[test_start:test_end].copy()

    print(
        f"\nFold {fold + 1}: "
        f"train rows={len(train)}, test rows={len(test)}, "
        f"test dates={test['date'].min().date()} to "
        f"{test['date'].max().date()}"
    )

    actual = test[TARGET].to_numpy(dtype=float)

    # Naive baseline
    naive_preds = df[TARGET].iloc[
        test_start - 1:test_end - 1
    ].to_numpy(dtype=float)

    fold_models = {
        "Naive Previous Observation": naive_preds,
    }

    # AutoReg rolling one-step predictions
    history = train[TARGET].astype(float).tolist()
    ar_preds = []

    for actual_value in actual:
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

    fold_models["AutoReg (30 lags)"] = np.asarray(ar_preds)

    # Random Forest variants
    for model_name, external_cols in FEATURE_GROUPS.items():
        selected_features = lag_features + external_cols

        # Rows without complete BDI lag features are excluded.
        # External missing values are imputed using training data.
        train_valid = train.dropna(subset=lag_features)

        X_train = train_valid[selected_features]
        y_train = train_valid[TARGET].astype(float)
        X_test = test[selected_features]

        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            ),
        )

        model.fit(X_train, y_train)
        fold_models[model_name] = model.predict(X_test)

    # Save metrics and predictions for every model in this fold.
    for model_name, preds in fold_models.items():
        fold_results.append({
            "fold": fold + 1,
            "model": model_name,
            "train_rows": len(train),
            "test_rows": len(test),
            "test_start": test["date"].iloc[0],
            "test_end": test["date"].iloc[-1],
            **calculate_metrics(actual, preds),
        })

        for i, pred in enumerate(preds):
            all_predictions.append({
                "fold": fold + 1,
                "date": test["date"].iloc[i],
                "model": model_name,
                "actual_bdi": actual[i],
                "predicted_bdi": float(pred),
            })


# --------------------------------------------------
# 4. Save results
# --------------------------------------------------

fold_df = pd.DataFrame(fold_results)
pred_df = pd.DataFrame(all_predictions)

fold_path = OUTPUT_DIR / "external_walk_forward_fold_results.csv"
pred_path = OUTPUT_DIR / "external_walk_forward_predictions.csv"
summary_path = OUTPUT_DIR / "external_walk_forward_summary.csv"

fold_df.to_csv(fold_path, index=False)
pred_df.to_csv(pred_path, index=False)

summary_rows = []

for model_name, group in pred_df.groupby("model"):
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
print("Saved predictions:", pred_path)
print("Saved summary:", summary_path)
print("\nExternal-feature validation completed.")