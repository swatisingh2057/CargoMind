
from src.database import get_vessels, get_ports
from src.feasibility import evaluate_vessels

# Load prototype vessel and port data from SQLite
vessels = get_vessels()
ports = get_ports()

# Test scenario
cargo_tonnes = 50000
selected_port_name = "Paradip (prototype constraints)"

matches = ports[ports["port_name"] == selected_port_name]

if matches.empty:
    raise ValueError(f"Port not found: {selected_port_name}")

port = matches.iloc[0]

print(f"Selected port: {port['port_name']}")
print(f"Required cargo: {cargo_tonnes:,.0f} tonnes")
print("\nVessel feasibility results:")

results = evaluate_vessels(vessels, cargo_tonnes, port)

columns = [
    "vessel_name",
    "dwt",
    "cargo_ok",
    "draft_ok",
    "loa_ok",
    "beam_ok",
    "feasible",
    "reason",
]

print(results[columns].to_string(index=False))

print("\nFeasible vessels:")
feasible = results[results["feasible"]]

if feasible.empty:
    print("No vessels passed all four checks.")
else:
    print(feasible["vessel_name"].to_string(index=False))

print("\nFeasibility test completed.")
