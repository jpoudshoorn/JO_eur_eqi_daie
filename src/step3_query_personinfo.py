import os
import psycopg
from datetime import date, datetime
from dotenv import dotenv_values, load_dotenv
from pathlib import Path
from psycopg.rows import dict_row
from typing import Any


def get_db_connection() -> psycopg.Connection:
    """Create a PostgreSQL connection based on environment variables."""
    env_file = Path(__file__).with_name(".env")
    file_config = dotenv_values(env_file)
    load_dotenv(env_file)

    required_vars = ["DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"]
    placeholders = {"", "none", "null"}
    for var in required_vars:
        value = os.getenv(var)
        if value is None or value.strip().lower() in placeholders:
            file_value = file_config.get(var)
            if file_value and file_value.strip().lower() not in placeholders:
                os.environ[var] = file_value

    missing = [
        var
        for var in required_vars
        if not os.getenv(var) or os.getenv(var).strip().lower() in placeholders
    ]
    if missing:
        raise ValueError(f"Missing environment variables: {', '.join(missing)}")

    conninfo = (
        f"host={os.getenv('DB_HOST')} "
        f"port={os.getenv('DB_PORT')} "
        f"dbname={os.getenv('DB_NAME')} "
        f"user={os.getenv('DB_USER')} "
        f"password={os.getenv('DB_PASSWORD')}"
    )
    return psycopg.connect(conninfo, row_factory=dict_row)


def parse_numeric_keys(raw_keys: list[str]) -> list[tuple[int, int]]:
    """Convert keys like '1_100000' to numeric (inhpl, bnnummer)-tuples."""
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    for raw_key in raw_keys:
        if not raw_key or "_" not in raw_key:
            continue

        inhpl_str, bnnummer_str = raw_key.split("_", 1)
        try:
            inhpl = int(inhpl_str.strip())
            bnnummer = int(bnnummer_str.strip())
        except ValueError:
            # Skip non-numeric keys or log them separately
            continue

        pair = (inhpl, bnnummer)
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)

    return pairs


def fetch_clients_by_numeric_keys(conn: psycopg.Connection, raw_keys: list[str]) -> list[dict]:
    pairs = parse_numeric_keys(raw_keys)
    if not pairs:
        return []

    values_placeholder = ", ".join(["(%s, %s)"] * len(pairs))
    query = f"""
        SELECT inhpl, bnnummer, achternaam, geboortedatum, bsnnummer
        FROM clients
        WHERE (inhpl, bnnummer) IN (VALUES {values_placeholder});
    """
    params = tuple(value for pair in pairs for value in pair)

    with conn.cursor() as cur:
        cur.execute(query, params)
        return cur.fetchall()


def main() -> None:
    test_keys = ["1_100000", "1_102439", "2_200001", "invalid_key", "3_26"]
    parsed_keys = parse_numeric_keys(test_keys)
    print(f"Parsed keys: {parsed_keys}")

    with get_db_connection() as conn:
        clients = fetch_clients_by_numeric_keys(conn, test_keys)

    print(f"Found {len(clients)} matching client(s).")

    for client in clients:
        print(client)


def serialize_client_row(row: dict[str, Any]) -> dict[str, Any]:
    """Make a database row JSON/XCom-friendly."""
    serialized = dict(row)
    for key, val in serialized.items():
        if isinstance(val, (date, datetime)):
            serialized[key] = val.isoformat()
    return serialized


def lookup_clients_for_keys(
    raw_keys: list[str],
    conn: psycopg.Connection | None = None,
) -> list[dict[str, Any]]:
    """Fetch clients for a list of keys and return an XCom-friendly list."""
    if not raw_keys:
        return []

    if conn is not None:
        rows = fetch_clients_by_numeric_keys(conn, raw_keys)
    else:
        with get_db_connection() as db_conn:
            rows = fetch_clients_by_numeric_keys(db_conn, raw_keys)

    return [serialize_client_row(r) for r in rows]


if __name__ == "__main__":
    main()