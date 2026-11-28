
from src.database import (
    get_freight_data,
    get_vessels,
    get_ports,
    get_scenarios,
)

print("\n1. Historical freight data")
freight = get_freight_data()
print(f"Rows: {len(freight)}")
print(f"Columns: {freight.columns.tolist()}")
print(freight.tail(5).to_string(index=False))

print("\n2. Available vessels")
vessels = get_vessels()
print(vessels.to_string(index=False))

print("\n3. Available ports")
ports = get_ports()
print(ports.to_string(index=False))

print("\n4. Saved scenarios")
scenarios = get_scenarios()
print(scenarios.to_string(index=False) if not scenarios.empty
      else "No scenarios saved yet.")

print("\nDatabase module checks completed.")
