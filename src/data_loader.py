
from pathlib import Path
import sqlite3
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "database" / "freight_system.db"


def get_db_connection():
    return sqlite3.connect(DB_PATH)


def load_bdi():
    with get_db_connection() as con:
        df = pd.read_sql(
            """
            SELECT date, freight_index AS bdi
            FROM freight_data
            ORDER BY date
            """,
            con
        )

    df["date"] = pd.to_datetime(df["date"])
    df["bdi"] = pd.to_numeric(df["bdi"], errors="coerce")

    df = (
        df.dropna(subset=["date", "bdi"])
        .drop_duplicates("date")
        .sort_values("date")
    )

    return df.reset_index(drop=True)


def load_vessels():
    with get_db_connection() as con:
        return pd.read_sql(
            "SELECT * FROM vessels ORDER BY dwt DESC",
            con
        )


def load_ports():
    with get_db_connection() as con:
        return pd.read_sql(
            "SELECT * FROM ports ORDER BY port_name",
            con
        )


def load_sources():
    with get_db_connection() as con:
        return pd.read_sql(
            "SELECT * FROM data_sources ORDER BY source_id",
            con
        )
