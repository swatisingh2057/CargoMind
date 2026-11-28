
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
TEST_FRACTION = 0.20
LAGS = [1, 2, 3, 7, 14, 30]

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found. Run python preprocess_data.py first."
    )

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

if df["date"].duplicated().any():
    raise ValueError("Duplicate dates detected in the prepared dataset.")

if df[TARGET].isna().any():
    raise ValueError("The BDI target contains missing values.")

print("Dataset loaded:", df.shape)
print("Date range:", df["date"].min(), "to", df["date"].max())


# --------------------------------------------------
# 2. Define chronological train/test split
# --------------------------------------------------

split_idx = int(len(df) * (1 - TEST_FRACTION))

train = df.iloc[:split_idx].copy()
test = df.iloc[split_idx:].copy()

print("\nTraining observations:", len(train))
print("Testing observations:", len(test))
print("Training ends:", train["date"].max())
print("Testing starts:", test["date"].min())


# --------------------------------------------------
# 3. Metrics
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


results = []
predictions = pd.DataFrame({
    "date": test["date"].to_numpy(),
    "actual_bdi": test[TARGET].to_numpy(),
})


# --------------------------------------------------
# 4. Model 1: Naive previous-observation baseline
# --------------------------------------------------

# At each test date, predict using the immediately
# preceding observed BDI value. No future target is used.

naive_predictions = df[TARGET].iloc[split_idx - 1:-1].to_numpy()
actual_test = test[TARGET].to_numpy()

predictions["naive_prediction"] = naive_predictions

results.append({
    "model": "Naive Previous Observation",
    **calculate_metrics(actual_test, naive_predictions),
})


# --------------------------------------------------
# 5. Model 2: Autoregressive model
# --------------------------------------------------

# Fit using training observations only.
# The test predictions are generated recursively:
# after the first test prediction, the model uses its
# own previous predictions rather than actual test values.

ar_order = 30

ar_model = AutoReg(
    train[TARGET].astype(float),
    lags=ar_order,
    trend="ct",
).fit()

ar_predictions = np.asarray(
    ar_model.forecast(steps=len(test)),
    dtype=float,
)

predictions["autoregressive_prediction"] = ar_predictions

results.append({
    "model": "AutoReg (30 lags)",
    **calculate_metrics(actual_test, ar_predictions),
})


# --------------------------------------------------
# 6. Model 3: Random Forest using BDI history
# --------------------------------------------------

# Each training row uses only prior BDI observations.
# No future values are included in the predictors.

feature_df = df[["date", TARGET]].copy()

for lag in LAGS:
    feature_df[f"bdi_lag_{lag}"] = feature_df[TARGET].shift(lag)

feature_cols = [f"bdi_lag_{lag}" for lag in LAGS]

feature_df = feature_df.dropna().reset_index(drop=True)

# Keep the same calendar split as the original dataset.
train_features = feature_df[
    feature_df["date"] < test["date"].min()
].copy()

test_features = feature_df[
    feature_df["date"] >= test["date"].min()
].copy()

X_train = train_features[feature_cols]
y_train = train_features[TARGET]

X_test = test_features[feature_cols]
y_test = test_features[TARGET]

rf_model = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1,
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

predictions["random_forest_prediction"] = rf_predictions

results.append({
    "model": "Random Forest (BDI lags only)",
    **calculate_metrics(y_test, rf_predictions),
})


# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE").reset_index(drop=True)

results_path = OUTPUT_DIR / "baseline_model_results.csv"
predictions_path = OUTPUT_DIR / "baseline_predictions.csv"

results_df.to_csv(results_path, index=False)
predictions.to_csv(predictions_path, index=False)

print("\nMODEL COMPARISON")
print(results_df.round(3).to_string(index=False))

print("\nSaved model metrics:", results_path)
print("Saved test predictions:", predictions_path)


# --------------------------------------------------
# 8. Save Random Forest feature importance
# --------------------------------------------------

importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": rf_model.feature_importances_,
}).sort_values("importance", ascending=False)

importance_path = OUTPUT_DIR / "bdi_lag_feature_importance.csv"
importance_df.to_csv(importance_path, index=False)

print("\nRANDOM FOREST FEATURE IMPORTANCE")
print(importance_df.to_string(index=False))
print("\nBaseline experiments completed.")