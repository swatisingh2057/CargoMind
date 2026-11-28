
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline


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
    raise ValueError("Duplicate dates detected.")

if df[TARGET].isna().any():
    raise ValueError("The BDI target contains missing values.")

split_idx = int(len(df) * (1 - TEST_FRACTION))
test_start = df.iloc[split_idx]["date"]

print("Dataset loaded:", df.shape)
print("Training ends:", df.iloc[split_idx - 1]["date"])
print("Testing starts:", test_start)


# --------------------------------------------------
# 2. Define feature groups
# --------------------------------------------------

lag_features = [f"bdi_lag_{lag}" for lag in LAGS]

feature_groups = {
    "A - BDI lags only": [],
    "B - BDI lags + Brent crude": [
        "brent_crude",
    ],
    "C - BDI lags + stock indices": [
        "snp500",
        "ftse100",
    ],
    "D - BDI lags + commodity indicators": [
        "brent_crude",
        "bhp_group_stocks",
        "rio_tinto_stocks",
        "lme_al",
        "lme_al_inventory",
    ],
}

for group_name, external_cols in feature_groups.items():
    missing_cols = [col for col in external_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"{group_name}: missing columns {missing_cols}"
        )


# --------------------------------------------------
# 3. Create lag features
# --------------------------------------------------

data = df[["date", TARGET] + sorted(
    set(col for cols in feature_groups.values() for col in cols)
)].copy()

for lag in LAGS:
    data[f"bdi_lag_{lag}"] = data[TARGET].shift(lag)

# Drop rows only when required BDI lag features are missing.
data = data.dropna(subset=lag_features).reset_index(drop=True)

train = data[data["date"] < test_start].copy()
test = data[data["date"] >= test_start].copy()

y_train = train[TARGET].astype(float)
y_test = test[TARGET].astype(float)

print("Training rows:", len(train))
print("Testing rows:", len(test))


# --------------------------------------------------
# 4. Metrics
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
# 5. Run each experiment
# --------------------------------------------------

results = []
prediction_output = pd.DataFrame({
    "date": test["date"].to_numpy(),
    "actual_bdi": y_test.to_numpy(),
})

for group_name, external_cols in feature_groups.items():
    selected_features = lag_features + external_cols

    X_train = train[selected_features].copy()
    X_test = test[selected_features].copy()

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
    test_predictions = model.predict(X_test)

    prediction_column = group_name.split(" - ")[0] + "_prediction"
    prediction_output[prediction_column] = test_predictions

    results.append({
        "experiment": group_name,
        "external_feature_count": len(external_cols),
        **calculate_metrics(y_test, test_predictions),
    })


# --------------------------------------------------
# 6. Save and display results
# --------------------------------------------------

results_df = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)

results_path = OUTPUT_DIR / "selected_feature_results.csv"
predictions_path = OUTPUT_DIR / "selected_feature_predictions.csv"

results_df.to_csv(results_path, index=False)
prediction_output.to_csv(predictions_path, index=False)

print("\nSELECTED FEATURE EXPERIMENTS")
print(results_df.round(3).to_string(index=False))

baseline_mae = results_df.loc[
    results_df["experiment"] == "A - BDI lags only", "MAE"
].iloc[0]

print("\nMAE change relative to baseline:")
for _, row in results_df.iterrows():
    change = (baseline_mae - row["MAE"]) / baseline_mae * 100
    print(f"{row['experiment']}: {change:+.2f}% MAE improvement")

print("\nSaved metrics:", results_path)
print("Saved predictions:", predictions_path)
print("\nExperiment completed.")