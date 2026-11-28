
from pathlib import Path
import sqlite3
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "database" / "freight_system.db"


def get_connection():
    """Create a connection to the project SQLite database."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def get_freight_data():
    """Load historical freight index observations in date order."""
    with get_connection() as con:
        df = pd.read_sql_query(
            """
            SELECT date, freight_index AS bdi
            FROM freight_data
            ORDER BY date
            """,
            con,
            parse_dates=["date"],
        )

    if df.empty:
        raise ValueError("No freight observations found in the database.")

    return df


def get_vessels():
    """Retrieve available vessel specifications."""
    with get_connection() as con:
        return pd.read_sql_query(
            """
            SELECT vessel_id, vessel_name, vessel_type,
                   dwt, draft, loa, beam
            FROM vessels
            ORDER BY vessel_name
            """,
            con,
        )


def get_ports():
    """Retrieve available port constraints."""
    with get_connection() as con:
        return pd.read_sql_query(
            """
            SELECT port_id, port_name, max_draft,
                   max_loa, max_beam, cargo_type
            FROM ports
            ORDER BY port_name
            """,
            con,
        )


def save_scenario(
    cargo_tonnes,
    port_name,
    vessel_name,
    horizon,
    forecast_value,
):
    """Save a forecast scenario and return its database ID."""
    if cargo_tonnes is not None and cargo_tonnes < 0:
        raise ValueError("Cargo quantity cannot be negative.")

    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Forecast horizon must be a positive integer.")

    with get_connection() as con:
        cursor = con.execute(
            """
            INSERT INTO scenarios (
                created_at,
                cargo_tonnes,
                port_name,
                vessel_name,
                forecast_horizon,
                forecast_value
            )
            VALUES (datetime('now'), ?, ?, ?, ?, ?)
            """,
            (
                cargo_tonnes,
                port_name,
                vessel_name,
                horizon,
                forecast_value,
            ),
        )
        scenario_id = cursor.lastrowid

    return scenario_id


def get_scenarios(limit=100):
    """Retrieve the most recently saved scenarios."""
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Limit must be a positive integer.")

    with get_connection() as con:
        return pd.read_sql_query(
            """
            SELECT scenario_id, created_at, cargo_tonnes,
                   port_name, vessel_name, forecast_horizon,
                   forecast_value
            FROM scenarios
            ORDER BY scenario_id DESC
            LIMIT ?
            """,
            con,
            params=(limit,),
        )
def delete_scenario(scenario_id):
    con = get_connection()

    try:
        cursor = con.cursor()

        cursor.execute(
            "DELETE FROM scenarios WHERE scenario_id = ?",
            (scenario_id,)
        )

        deleted = cursor.rowcount
        con.commit()

        return deleted > 0

    finally:
        con.close()


def add_reference_ports():
    """Permanently insert additional reference ports without duplicates."""

    reference_ports = [
        ("Melbourne", 14.0, 349.0, 50.0, "Dry Bulk"),
        ("Houston", 13.7, 274.3, 44.1, "Dry Bulk"),
        ("Singapore", 17.5, 400.0, 62.0, "Dry Bulk"),
        ("Rotterdam", 22.5, 400.0, 61.5, "Dry Bulk"),
    ]

    inserted = []

    with get_connection() as con:

        # Check whether the required columns exist
        columns = {
            row[1]
            for row in con.execute("PRAGMA table_info(ports)").fetchall()
        }

        required_columns = {
            "port_name",
            "max_draft",
            "max_loa",
            "max_beam",
            "cargo_type",
        }

        missing = required_columns - columns

        if missing:
            raise RuntimeError(
                "The ports table is missing these columns: "
                + ", ".join(sorted(missing))
            )

        for name, draft, loa, beam, cargo_type in reference_ports:

            # Avoid inserting a port that already exists
            exists = con.execute(
                """
                SELECT 1
                FROM ports
                WHERE LOWER(TRIM(port_name)) = LOWER(TRIM(?))
                LIMIT 1
                """,
                (name,),
            ).fetchone()

            if exists:
                continue

            con.execute(
                """
                INSERT INTO ports (
                    port_name,
                    max_draft,
                    max_loa,
                    max_beam,
                    cargo_type
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, draft, loa, beam, cargo_type),
            )

            inserted.append(name)

    return inserted
