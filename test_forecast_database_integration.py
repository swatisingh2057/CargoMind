
from src.database import get_freight_data, get_vessels, get_ports
from src.forecasting import forecast_future, latest_summary

print("1. Loading freight data from SQLite...")
freight = get_freight_data()
print(f"Loaded {len(freight)} observations.")
print(f"Date range: {freight['date'].min().date()} to "
      f"{freight['date'].max().date()}")

print("\n2. Checking the latest BDI summary...")
date, bdi, change, pct = latest_summary(freight)
print(f"Latest date: {date}")
print(f"Latest BDI: {bdi}")
print(f"Change from previous observation: {change}")
print(f"Percentage change: {pct:.2f}%")

print("\n3. Generating a 7-observation forecast...")
forecast = forecast_future(
    freight,
    model_name="AutoReg (30 lags)",
    horizon=7,
)
print(forecast.to_string(index=False))

print("\n4. Checking vessel and port availability...")
print(f"Vessels available: {len(get_vessels())}")
print(f"Ports available: {len(get_ports())}")

print("\nIntegration test completed.")
