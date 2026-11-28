
from pathlib import Path
import pandas as pd

from src.forecasting import (
    evaluate_models,
    forecast_future,
    latest_summary,
)

data_path = (
    Path(__file__).resolve().parent
    / "data"
    / "processed"
    / "freight_model_dataset.csv"
)

df = pd.read_csv(data_path, parse_dates=["date"])

print("\n1. Latest BDI summary")
print(latest_summary(df))

print("\n2. Forecast next 7 observations")
forecast = forecast_future(
    df,
    model_name="AutoReg (30 lags)",
    horizon=7,
)
print(forecast.to_string(index=False))

print("\n3. Forecast horizon = 14")
forecast_14 = forecast_future(
    df,
    model_name="AutoReg (30 lags)",
    horizon=14,
)
print(forecast_14.to_string(index=False))

print("\n4. Rolling one-step model evaluation")
results, features, _ = evaluate_models(df)
print(results.round(3).to_string(index=False))

print("\nAll forecasting module checks completed.")
