
import sqlite3
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

DB_PATH = RAW_DIR / "autonomous-metal-db.db"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("FREIGHT CHARTERING AI — DATA AUDIT")
print("=" * 60)

if not DB_PATH.exists():
    raise FileNotFoundError(
        f"Database not found: {DB_PATH}\n"
        "Check that autonomous-metal-db.db is inside data/raw/."
    )

print(f"\nDatabase: {DB_PATH}")
print(f"Output folder: {OUTPUT_DIR}")


# --------------------------------------------------
# 2. Connect to the source database
# --------------------------------------------------

with sqlite3.connect(DB_PATH) as conn:

    tables = pd.read_sql_query(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        ORDER BY name
        """,
        conn,
    )

    print("\n1. TABLES FOUND")
    print(tables.to_string(index=False))

    # Store database tables in memory for auditing.
    table_data = {}

    for table_name in tables["name"]:
        # Table names come from SQLite's own table listing.
        quoted_name = '"' + table_name.replace('"', '""') + '"'

        df = pd.read_sql_query(
            f"SELECT * FROM {quoted_name}",
            conn,
        )

        table_data[table_name] = df

        print(f"\n{'-' * 60}")
        print(f"TABLE: {table_name}")
        print(f"Rows: {len(df):,}")
        print(f"Columns: {list(df.columns)}")

        if "date" in df.columns:
            dates = pd.to_datetime(df["date"], errors="coerce")

            print("Start date:", dates.min())
            print("End date:", dates.max())
            print("Invalid dates:", dates.isna().sum())
            print("Duplicate dates:", dates.duplicated().sum())

        print("\nMissing values:")
        print(df.isna().sum().to_string())


# --------------------------------------------------
# 3. Audit the BDI target series
# --------------------------------------------------

bdi = table_data["baltic-dry-index"].copy()

bdi["date"] = pd.to_datetime(bdi["date"], errors="coerce")
bdi["baltic_dry_index"] = pd.to_numeric(
    bdi["baltic_dry_index"], errors="coerce"
)

bdi = bdi.sort_values("date")

print("\n2. BDI SUMMARY")
print(bdi["baltic_dry_index"].describe())

print("\nBDI duplicate dates:", bdi["date"].duplicated().sum())
print("Missing BDI values:", bdi["baltic_dry_index"].isna().sum())

plt.figure(figsize=(13, 5))
plt.plot(bdi["date"], bdi["baltic_dry_index"])
plt.title("Baltic Dry Index — Historical Data")
plt.xlabel("Date")
plt.ylabel("BDI")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "bdi_historical.png", dpi=150)
plt.close()

print("\nSaved BDI chart: data/processed/bdi_historical.png")


# --------------------------------------------------
# 4. Summarize market indicators
# --------------------------------------------------

market = table_data["google-finance-index"].copy()

market["date"] = pd.to_datetime(market["date"], errors="coerce")
market["index_value"] = pd.to_numeric(
    market["index_value"], errors="coerce"
)

market_summary = (
    market.groupby("index")
    .agg(
        observations=("index_value", "count"),
        start_date=("date", "min"),
        end_date=("date", "max"),
        missing_values=("index_value", lambda x: x.isna().sum()),
        duplicate_dates=("date", lambda x: x.duplicated().sum()),
    )
    .reset_index()
)

print("\n3. MARKET INDICATORS")
print(market_summary.to_string(index=False))

market_summary.to_csv(
    OUTPUT_DIR / "market_variable_summary.csv",
    index=False,
)


# --------------------------------------------------
# 5. Investigate aluminium data quality
# --------------------------------------------------

aluminium_price = table_data["lme-aluminum-spot-prices"].copy()
aluminium_inventory = table_data["lme-aluminum-daily-inventory"].copy()

aluminium_price["date"] = pd.to_datetime(
    aluminium_price["date"], errors="coerce"
)
aluminium_inventory["date"] = pd.to_datetime(
    aluminium_inventory["date"], errors="coerce"
)

print("\n4. ALUMINIUM PRICE DUPLICATES")

duplicate_rows = aluminium_price[
    aluminium_price["date"].duplicated(keep=False)
].sort_values("date")

if duplicate_rows.empty:
    print("No duplicate dates found.")
else:
    print(duplicate_rows.to_string(index=False))

# We report duplicates here. We do not modify the raw source data.


# --------------------------------------------------
# 6. Build a preliminary exploratory dataset
# --------------------------------------------------

market_wide = market.pivot_table(
    index="date",
    columns="index",
    values="index_value",
    aggfunc="mean",
).reset_index()

# The following aggregation is only for preliminary exploration.
# Any duplicate-date treatment must be documented in preprocessing.
aluminium_price["lme_al"] = pd.to_numeric(
    aluminium_price["lme_al"], errors="coerce"
)

aluminium_price_exploratory = (
    aluminium_price.groupby("date", as_index=False)["lme_al"]
    .mean()
)

aluminium_inventory["lme_al_inventory"] = pd.to_numeric(
    aluminium_inventory["lme_al_inventory"], errors="coerce"
)

analysis_df = bdi.merge(
    market_wide,
    on="date",
    how="left",
)

analysis_df = analysis_df.merge(
    aluminium_price_exploratory,
    on="date",
    how="left",
)

analysis_df = analysis_df.merge(
    aluminium_inventory[["date", "lme_al_inventory"]],
    on="date",
    how="left",
)

analysis_df = analysis_df.sort_values("date").reset_index(drop=True)

print("\n5. PRELIMINARY DATASET")
print("Shape:", analysis_df.shape)
print("Date range:", analysis_df["date"].min(), "to", analysis_df["date"].max())

print("\nMissing values by variable:")
print(analysis_df.isna().sum().sort_values(ascending=False).to_string())

analysis_df.to_csv(
    OUTPUT_DIR / "freight_model_dataset_preliminary.csv",
    index=False,
)

print("\nSaved preliminary dataset.")


# --------------------------------------------------
# 7. Create a data dictionary
# --------------------------------------------------

data_dictionary = pd.DataFrame({
    "variable": analysis_df.columns,
    "data_type": [str(analysis_df[col].dtype) for col in analysis_df.columns],
    "missing_values": [int(analysis_df[col].isna().sum()) for col in analysis_df.columns],
    "unique_values": [int(analysis_df[col].nunique()) for col in analysis_df.columns],
})

data_dictionary.to_csv(
    OUTPUT_DIR / "data_dictionary.csv",
    index=False,
)

print("Saved data dictionary.")


# --------------------------------------------------
# 8. Initial correlation analysis
# --------------------------------------------------

numeric_df = analysis_df.select_dtypes(include=np.number)

correlations = (
    numeric_df.corr()["baltic_dry_index"]
    .drop("baltic_dry_index")
    .sort_values(ascending=False)
)

print("\n6. CORRELATION WITH BDI")
print(correlations.to_string())

correlations.rename("correlation_with_bdi").to_csv(
    OUTPUT_DIR / "bdi_correlations.csv"
)

if not correlations.empty:
    correlations.sort_values().plot(
        kind="barh",
        figsize=(10, 7),
        title="Candidate Variable Correlations with BDI",
    )

    plt.xlabel("Correlation")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "bdi_correlations.png", dpi=150)
    plt.close()

    print("Saved correlation chart.")


# --------------------------------------------------
# 9. Finish
# --------------------------------------------------

print("\n" + "=" * 60)
print("DATA AUDIT COMPLETED")
print("=" * 60)
print("Check the data/processed/ folder for the output files.")