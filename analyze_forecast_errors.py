
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "external_walk_forward_predictions.csv"
)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Prediction file not found. Run validate_external_features.py first."
    )

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df["absolute_error"] = (
    df["actual_bdi"] - df["predicted_bdi"]
).abs()

df["signed_error"] = (
    df["predicted_bdi"] - df["actual_bdi"]
)

# 1. Error summary by fold and model
print("\nERROR SUMMARY BY FOLD")
summary = (
    df.groupby(["fold", "model"])
    .agg(
        observations=("actual_bdi", "size"),
        MAE=("absolute_error", "mean"),
        max_absolute_error=("absolute_error", "max"),
        actual_min=("actual_bdi", "min"),
        actual_max=("actual_bdi", "max"),
        prediction_min=("predicted_bdi", "min"),
        prediction_max=("predicted_bdi", "max"),
    )
    .reset_index()
)

print(summary.round(2).to_string(index=False))

# 2. Inspect the first fold's Random Forest predictions
rf_name = "RF - BDI lags only"

fold1_rf = df[
    (df["fold"] == 1) & (df["model"] == rf_name)
].copy()

if not fold1_rf.empty:
    print("\nLARGEST RANDOM FOREST ERRORS — FOLD 1")

    worst = fold1_rf.nlargest(10, "absolute_error")[
        [
            "date",
            "actual_bdi",
            "predicted_bdi",
            "signed_error",
            "absolute_error",
        ]
    ]

    print(worst.round(2).to_string(index=False))

    print("\nFOLD 1 RANDOM FOREST ERROR DETAILS")
    print("Mean signed error:", round(fold1_rf["signed_error"].mean(), 2))
    print("Actual BDI mean:", round(fold1_rf["actual_bdi"].mean(), 2))
    print("Predicted BDI mean:", round(fold1_rf["predicted_bdi"].mean(), 2))
else:
    print("\nNo Fold 1 predictions found for:", rf_name)

# 3. Compare the best model and the naive baseline in Fold 1
print("\nFOLD 1 MODEL COMPARISON")

fold1 = df[df["fold"] == 1]

comparison = (
    fold1.groupby("model")
    .agg(
        MAE=("absolute_error", "mean"),
        RMSE=("signed_error", lambda x: np.sqrt(np.mean(x ** 2))),
        mean_signed_error=("signed_error", "mean"),
    )
    .reset_index()
    .sort_values("MAE")
)

print(comparison.round(2).to_string(index=False))

print("\nError analysis completed.")
