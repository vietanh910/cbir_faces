"""Read project settings and resolve paths from the repository root."""

from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict[str, Any]:
    """Read the shared YAML configuration."""
    import yaml

    return yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))


def project_path(value: str) -> Path:
    """Resolve a path from config.yaml independently of the working directory."""
    return PROJECT_ROOT / value


def read_connection_settings(env_file: Path) -> dict[str, str | int]:
    """Read the connection fields for cbir_faces without interpolating credentials."""
    if not env_file.is_file():
        raise FileNotFoundError(f"Chưa có {env_file}. Hãy sao chép .env.example và điền thông tin.")

    from dotenv import dotenv_values

    values = dotenv_values(env_file, encoding="utf-8-sig", interpolate=False)
    required = ("MYSQL_HOST", "MYSQL_PORT", "MYSQL_USER", "MYSQL_PASSWORD", "MYSQL_DATABASE")
    credentials = {key: value for key in required if (value := values.get(key))}
    missing = [key for key in required if key not in credentials]
    if missing:
        raise ValueError(f"Thiếu biến trong .env: {', '.join(missing)}")
    if credentials["MYSQL_DATABASE"] != "cbir_faces":
        raise ValueError("MYSQL_DATABASE phải là cbir_faces.")
    try:
        port = int(credentials["MYSQL_PORT"])
    except ValueError:
        raise ValueError("MYSQL_PORT phải là số nguyên.") from None
    if not 1 <= port <= 65535:
        raise ValueError("MYSQL_PORT phải nằm trong khoảng 1–65535.")
    return {
        "host": credentials["MYSQL_HOST"],
        "port": port,
        "user": credentials["MYSQL_USER"],
        "password": credentials["MYSQL_PASSWORD"],
        "database": credentials["MYSQL_DATABASE"],
    }
