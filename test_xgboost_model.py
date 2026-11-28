
from src.data_loader import load_bdi
from src.xgboost_model import evaluate_xgboost, forecast_xgboost

df = load_bdi()

print("\nXGBOOST CHRONOLOGICAL EVALUATION")
results = evaluate_xgboost(df, test_fraction=0.20)

for key, value in results.items():
    print(f"{key}: {value}")

print("\nXGBOOST 7-STEP FORECAST")
forecast = forecast_xgboost(df, horizon=7)
print(forecast.to_string(index=False))

assert results["MAE"] >= 0
assert results["RMSE"] >= 0
assert results["test_rows"] > 0
assert len(forecast) == 7
assert forecast["forecast_bdi"].notna().all()
assert (forecast["forecast_bdi"] >= 0).all()

print("\nAll XGBoost checks passed.")
