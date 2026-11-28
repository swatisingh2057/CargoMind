
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "database" / "freight_system.db"

def check_database():
    if not DB_PATH.exists():
        print(f"Database not found: {DB_PATH}")
        return

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()

        tables = cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """).fetchall()

        print(f"Database: {DB_PATH}")
        print("\nDATABASE SCHEMA")

        for (table_name,) in tables:
            print(f"\nTable: {table_name}")

            columns = cursor.execute(
                f'PRAGMA table_info("{table_name}")'
            ).fetchall()

            for column in columns:
                column_id, name, data_type, not_null, default, primary_key = column
                print(
                    f"  {name} | {data_type} | "
                    f"Primary key: {bool(primary_key)} | "
                    f"Not null: {bool(not_null)}"
                )

            count = cursor.execute(
                f'SELECT COUNT(*) FROM "{table_name}"'
            ).fetchone()[0]

            print(f"  Existing rows: {count}")

            if table_name == "ports":
                print("\n  PORT RECORDS:")

                records = cursor.execute(
                    "SELECT * FROM ports"
                ).fetchall()

                for record in records:
                    print(" ", record)

if __name__ == "__main__":
    check_database()
