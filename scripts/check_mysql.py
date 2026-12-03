"""Inspect the existing MySQL database and its default character set."""

import sys
from importlib.metadata import version

from src.config import load_config, project_path, read_connection_settings


def main() -> int:
    """Connect once, report versions and schema defaults, then close the connection."""
    try:
        config = load_config()
        settings = read_connection_settings(project_path(config["paths"]["env_file"]))
        import mysql.connector
    except ImportError as exc:
        print(f"{exc}. Hãy cài các gói từ requirements.txt vào .venv.", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1

    print(f"mysql-connector-python: {version('mysql-connector-python')}", flush=True)
    try:
        with mysql.connector.connect(**settings) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT VERSION(), DATABASE(), @@character_set_database, @@collation_database"
                )
                server_version, database, charset, collation = cursor.fetchone()
    except mysql.connector.Error as exc:
        print(exc, file=sys.stderr)
        return 1

    print(f"MySQL Server: {server_version}")
    print(f"Database: {database} | Charset mặc định: {charset} | Collation: {collation}")
    if charset != "utf8mb4":
        print("Charset mặc định của cbir_faces phải là utf8mb4.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
