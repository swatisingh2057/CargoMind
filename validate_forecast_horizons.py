
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.ar_model import AutoReg

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "freight_model_dataset.csv"

TARGET = "baltic_dry_index"
AR_ORDER = 30
INITIAL_TRAIN_FRACTION = 0.60
MAX_HORIZON = 14
ORIGIN_STEP = 14

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

y = df[TARGET].astype(float).to_numpy()
dates = df["date"]

if not np.isfinite(y).all():
    raise ValueError("BDI series contains missing or invalid values.")

initial_train_size = int(len(y) * INITIAL_TRAIN_FRACTION)

# Forecast origins are spaced 14 observations apart.
# Each origin uses only BDI observations available up to that date.
records = []

for origin in range(initial_train_size, len(y) - MAX_HORIZON + 1,
                    ORIGIN_STEP):

    history = y[:origin]
    actual_origin_date = dates.iloc[origin - 1]

    model = AutoReg(
        history,
        lags=AR_ORDER,
        trend="ct",
    ).fit()

    forecasts = np.asarray(
        model.forecast(steps=MAX_HORIZON),
        dtype=float,
    )

    for horizon in [1, 7, 14]:
        actual = float(y[origin + horizon - 1])
        predicted = float(forecasts[horizon - 1])

        # Naive multi-step forecast repeats the latest observed value.
        naive_predicted = float(history[-1])

        records.append({
            "origin_date": actual_origin_date,
            "target_date": dates.iloc[origin + horizon - 1],
            "horizon_observations": horizon,
            "model": "AutoReg (30 lags)",
            "actual_bdi": actual,
            "predicted_bdi": predicted,
        })

        records.append({
            "origin_date": actual_origin_date,
            "target_date": dates.iloc[origin + horizon - 1],
            "horizon_observations": horizon,
            "model": "Naive Last Value",
            "actual_bdi": actual,
            "predicted_bdi": naive_predicted,
        })

predictions = pd.DataFrame(records)
predictions["absolute_error"] = (
    predictions["actual_bdi"] - predictions["predicted_bdi"]
).abs()

predictions["squared_error"] = (
    predictions["actual_bdi"] - predictions["predicted_bdi"]
) ** 2

predictions["absolute_percentage_error"] = (
    predictions["absolute_error"]
    / predictions["actual_bdi"].abs().replace(0, np.nan)
) * 100

summary = (
    predictions.groupby(["horizon_observations", "model"])
    .agg(
        observations=("actual_bdi", "size"),
        MAE=("absolute_error", "mean"),
        RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
        MAPE_percent=("absolute_percentage_error", "mean"),
    )
    .reset_index()
    .sort_values(["horizon_observations", "MAE"])
)

output_path = ROOT / "data" / "processed"
predictions.to_csv(
    output_path / "forecast_horizon_predictions.csv",
    index=False,
)
summary.to_csv(
    output_path / "forecast_horizon_summary.csv",
    index=False,
)

print("\nFORECAST HORIZON COMPARISON")
print(summary.round(3).to_string(index=False))

print("\nSaved:")
print(output_path / "forecast_horizon_predictions.csv")
print(output_path / "forecast_horizon_summary.csv")
