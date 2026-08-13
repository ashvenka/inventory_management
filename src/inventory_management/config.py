from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .errors import ValidationError

SQLITE_URL_PREFIX = "sqlite:///"


@dataclass(frozen=True)
class ForecastSettings:
    epochs: int
    batch_size: int
    window_size: int
    horizon: int
    lstm_units: int
    validation_split: float
    train_fraction: float
    backtest_folds: int
    min_train_sequences: int
    random_seed: int
    interval_lower: float
    interval_upper: float
    artifact_dir: Path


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
    forecast: ForecastSettings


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


def _int_from_env(env: dict[str, str], key: str, default: int, minimum: int = 1) -> int:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValidationError(f"{key} must be an integer, got {raw!r}.") from exc
    if value < minimum:
        raise ValidationError(f"{key} must be at least {minimum}, got {value}.")
    return value


def _float_from_env(
    env: dict[str, str], key: str, default: float, minimum: float, maximum: float
) -> float:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValidationError(f"{key} must be a number, got {raw!r}.") from exc
    if not minimum <= value <= maximum:
        raise ValidationError(f"{key} must be between {minimum} and {maximum}, got {value}.")
    return value


def load_forecast_settings(env: dict[str, str], data_dir: Path) -> ForecastSettings:
    interval_lower = _float_from_env(env, "INVENTORY_FORECAST_INTERVAL_LOWER", 0.05, 0.0, 1.0)
    interval_upper = _float_from_env(env, "INVENTORY_FORECAST_INTERVAL_UPPER", 0.95, 0.0, 1.0)
    if interval_lower >= interval_upper:
        raise ValidationError(
            "INVENTORY_FORECAST_INTERVAL_LOWER must be smaller than INVENTORY_FORECAST_INTERVAL_UPPER."
        )
    artifact_dir = env.get("INVENTORY_FORECAST_ARTIFACT_DIR")
    return ForecastSettings(
        epochs=_int_from_env(env, "INVENTORY_FORECAST_EPOCHS", 100),
        batch_size=_int_from_env(env, "INVENTORY_FORECAST_BATCH_SIZE", 16),
        window_size=_int_from_env(env, "INVENTORY_FORECAST_WINDOW_SIZE", 12),
        horizon=_int_from_env(env, "INVENTORY_FORECAST_HORIZON", 6),
        lstm_units=_int_from_env(env, "INVENTORY_FORECAST_LSTM_UNITS", 64),
        validation_split=_float_from_env(env, "INVENTORY_FORECAST_VALIDATION_SPLIT", 0.1, 0.0, 0.9),
        train_fraction=_float_from_env(env, "INVENTORY_FORECAST_TRAIN_FRACTION", 0.8, 0.1, 1.0),
        backtest_folds=_int_from_env(env, "INVENTORY_FORECAST_BACKTEST_FOLDS", 5),
        min_train_sequences=_int_from_env(env, "INVENTORY_FORECAST_MIN_TRAIN_SEQUENCES", 12),
        random_seed=_int_from_env(env, "INVENTORY_FORECAST_RANDOM_SEED", 42, minimum=0),
        interval_lower=interval_lower,
        interval_upper=interval_upper,
        artifact_dir=Path(artifact_dir).expanduser() if artifact_dir else data_dir / "models",
    )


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
        forecast=load_forecast_settings(env, data_dir),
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
