
from src.data_loader import load_bdi
from src.lstm_model import evaluate_lstm, forecast_lstm

df = load_bdi()

print("\nLSTM CHRONOLOGICAL EVALUATION")
results = evaluate_lstm(df, test_fraction=0.20)

for key, value in results.items():
    print(f"{key}: {value}")

print("\nLSTM 7-STEP FORECAST")
forecast = forecast_lstm(df, horizon=7)
print(forecast.to_string(index=False))

assert results["MAE"] >= 0
assert results["RMSE"] >= 0
assert results["test_rows"] > 0
assert results["test_start"] <= results["test_end"]

assert len(forecast) == 7
assert forecast["forecast_bdi"].notna().all()
assert (forecast["forecast_bdi"] >= 0).all()
assert forecast["date"].is_monotonic_increasing

print("\nAll LSTM checks passed.")
