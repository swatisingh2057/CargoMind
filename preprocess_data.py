
import sqlite3
from pathlib import Path

import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "raw" / "autonomous-metal-db.db"
OUT_DIR = ROOT / "data" / "processed"

OUT_DIR.mkdir(parents=True, exist_ok=True)

if not DB_PATH.exists():
    raise FileNotFoundError(f"Source database not found: {DB_PATH}")

print("Starting preprocessing...")
print("Source database:", DB_PATH)


# --------------------------------------------------
# 2. Load raw tables
# --------------------------------------------------

with sqlite3.connect(DB_PATH) as conn:
    bdi = pd.read_sql_query(
        'SELECT date, baltic_dry_index FROM "baltic-dry-index"',
        conn,
    )

    market = pd.read_sql_query(
        'SELECT date, index_value, "index" FROM "google-finance-index"',
        conn,
    )

    aluminium = pd.read_sql_query(
        'SELECT date, lme_al FROM "lme-aluminum-spot-prices"',
        conn,
    )

    inventory = pd.read_sql_query(
        'SELECT date, lme_al_inventory FROM "lme-aluminum-daily-inventory"',
        conn,
    )


# --------------------------------------------------
# 3. Standardize dates and numeric values
# --------------------------------------------------

for df in (bdi, market, aluminium, inventory):
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

bdi["baltic_dry_index"] = pd.to_numeric(
    bdi["baltic_dry_index"], errors="coerce"
)

market["index_value"] = pd.to_numeric(
    market["index_value"], errors="coerce"
)

aluminium["lme_al"] = pd.to_numeric(
    aluminium["lme_al"], errors="coerce"
)

inventory["lme_al_inventory"] = pd.to_numeric(
    inventory["lme_al_inventory"], errors="coerce"
)

# Dates that cannot be interpreted are invalid records.
# Exclude them explicitly and report their counts.
for name, df in [
    ("BDI", bdi),
    ("Market", market),
    ("Aluminium", aluminium),
    ("Inventory", inventory),
]:
    invalid_count = int(df["date"].isna().sum())
    print(f"{name}: invalid date rows = {invalid_count}")
    df.dropna(subset=["date"], inplace=True)


# --------------------------------------------------
# 4. Verify BDI target uniqueness
# --------------------------------------------------

if bdi["date"].duplicated().any():
    raise ValueError(
        "BDI contains duplicate dates. Investigate before continuing."
    )

bdi = bdi.sort_values("date").reset_index(drop=True)


# --------------------------------------------------
# 5. Reshape market indicators
# --------------------------------------------------

# Confirm uniqueness for each indicator/date combination.
duplicate_market = market.duplicated(
    subset=["date", "index"], keep=False
)

print(
    "Duplicate market indicator/date rows:",
    int(duplicate_market.sum()),
)

if duplicate_market.any():
    duplicate_market_rows = market.loc[duplicate_market].sort_values(
        ["index", "date"]
    )
    duplicate_market_rows.to_csv(
        OUT_DIR / "market_duplicate_records.csv",
        index=False,
    )

    # Stop instead of silently combining conflicting market values.
    raise ValueError(
        "Duplicate market observations found. "
        "Inspect market_duplicate_records.csv before proceeding."
    )

market_wide = market.pivot(
    index="date",
    columns="index",
    values="index_value",
).reset_index()

market_wide.columns.name = None


# --------------------------------------------------
# 6. Handle the aluminium duplicate transparently
# --------------------------------------------------

aluminium_duplicates = aluminium[
    aluminium.duplicated("date", keep=False)
].sort_values("date")

aluminium_duplicates.to_csv(
    OUT_DIR / "aluminium_duplicate_records.csv",
    index=False,
)

print(
    "Aluminium duplicate rows documented:",
    len(aluminium_duplicates),
)

# Conservative decision: exclude the aluminium price series
# from the primary dataset until the conflicting observation
# is verified against its original source.
#
# The original values remain untouched in the source database.
# We can test this series later as a separate sensitivity experiment.

aluminium_primary = aluminium.drop_duplicates(
    subset=["date"], keep=False
)[["date", "lme_al"]]


# --------------------------------------------------
# 7. Check inventory uniqueness
# --------------------------------------------------

if inventory["date"].duplicated().any():
    raise ValueError(
        "Inventory contains duplicate dates. Investigate before continuing."
    )


# --------------------------------------------------
# 8. Merge using BDI dates as the primary calendar
# --------------------------------------------------

dataset = bdi.merge(
    market_wide,
    on="date",
    how="left",
    validate="one_to_one",
)

dataset = dataset.merge(
    aluminium_primary,
    on="date",
    how="left",
    validate="one_to_one",
)

dataset = dataset.merge(
    inventory,
    on="date",
    how="left",
    validate="one_to_one",
)

dataset = dataset.sort_values("date").reset_index(drop=True)


# --------------------------------------------------
# 9. Report missing values — do not fill them yet
# --------------------------------------------------

missing_report = pd.DataFrame({
    "variable": dataset.columns,
    "missing_count": [
        int(dataset[col].isna().sum()) for col in dataset.columns
    ],
    "missing_percent": [
        round(float(dataset[col].isna().mean() * 100), 2)
        for col in dataset.columns
    ],
})

missing_report.to_csv(
    OUT_DIR / "preprocessing_missing_report.csv",
    index=False,
)

print("\nMissing values after merging:")
print(missing_report.to_string(index=False))


# --------------------------------------------------
# 10. Save the preliminary cleaned dataset
# --------------------------------------------------

output_csv = OUT_DIR / "freight_model_dataset.csv"

dataset.to_csv(output_csv, index=False)

print("\nPreprocessing completed.")
print("Rows:", len(dataset))
print("Columns:", len(dataset.columns))
print("Date range:", dataset["date"].min(), "to", dataset["date"].max())
print("Saved:", output_csv)
print("Saved missing-value report.")
print("Saved aluminium duplicate investigation file.")