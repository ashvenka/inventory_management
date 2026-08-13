from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .errors import ValidationError

SQLITE_URL_PREFIX = "sqlite:///"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    seed_dir: Path
    database_url: str
    database_path: Path
    expiry_threshold_days: int
    low_stock_threshold: int
    bootstrap_admin_username: str | None
    bootstrap_admin_password: str | None


def project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd()


def database_path_from_url(database_url: str) -> Path:
    if not database_url.startswith(SQLITE_URL_PREFIX):
        raise ValidationError(
            f"Unsupported DATABASE_URL {database_url!r}: only {SQLITE_URL_PREFIX} URLs are supported."
        )
    remainder = database_url[len(SQLITE_URL_PREFIX):]
    if not remainder:
        raise ValidationError("DATABASE_URL must name a database file.")
    return Path(remainder).expanduser()


def _int_from_env(env: dict[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValidationError(f"{key} must be an integer, got {raw!r}.") from exc
    if value < 1:
        raise ValidationError(f"{key} must be at least 1, got {value}.")
    return value


def load_settings(env: dict[str, str] | None = None) -> Settings:
    env = dict(os.environ) if env is None else dict(env)
    root = project_root()

    data_dir = Path(env.get("INVENTORY_DATA_DIR") or root / "var").expanduser()
    seed_dir = Path(env.get("INVENTORY_SEED_DIR") or root / "data" / "seed").expanduser()
    database_url = env.get("DATABASE_URL") or f"{SQLITE_URL_PREFIX}{data_dir / 'inventory.db'}"

    return Settings(
        data_dir=data_dir,
        seed_dir=seed_dir,
        database_url=database_url,
        database_path=database_path_from_url(database_url),
        expiry_threshold_days=_int_from_env(env, "INVENTORY_EXPIRY_THRESHOLD_DAYS", 30),
        low_stock_threshold=_int_from_env(env, "INVENTORY_LOW_STOCK_THRESHOLD", 50),
        bootstrap_admin_username=env.get("INVENTORY_BOOTSTRAP_ADMIN_USERNAME") or None,
        bootstrap_admin_password=env.get("INVENTORY_BOOTSTRAP_ADMIN_PASSWORD") or None,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv(project_root() / ".env")
    return load_settings()
