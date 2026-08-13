from __future__ import annotations

from pathlib import Path

import pytest

from inventory_management.config import database_path_from_url, load_settings
from inventory_management.errors import ValidationError


def test_settings_default_to_a_gitignored_data_directory():
    settings = load_settings({})

    assert settings.data_dir.name == "var"
    assert settings.database_path == settings.data_dir / "inventory.db"
    assert settings.database_url.startswith("sqlite:///")
    assert settings.expiry_threshold_days == 30
    assert settings.low_stock_threshold == 50


def test_environment_overrides_are_honoured(tmp_path):
    settings = load_settings(
        {
            "INVENTORY_DATA_DIR": str(tmp_path / "state"),
            "INVENTORY_SEED_DIR": str(tmp_path / "seed"),
            "INVENTORY_EXPIRY_THRESHOLD_DAYS": "14",
            "INVENTORY_LOW_STOCK_THRESHOLD": "5",
        }
    )

    assert settings.data_dir == tmp_path / "state"
    assert settings.seed_dir == tmp_path / "seed"
    assert settings.database_path == tmp_path / "state" / "inventory.db"
    assert settings.expiry_threshold_days == 14
    assert settings.low_stock_threshold == 5


def test_explicit_database_url_wins(tmp_path):
    settings = load_settings({"DATABASE_URL": f"sqlite:///{tmp_path / 'custom.db'}"})

    assert settings.database_path == tmp_path / "custom.db"


def test_unsupported_database_urls_and_thresholds_are_rejected():
    with pytest.raises(ValidationError):
        database_path_from_url("postgresql://localhost/inventory")
    with pytest.raises(ValidationError):
        load_settings({"INVENTORY_LOW_STOCK_THRESHOLD": "0"})
    with pytest.raises(ValidationError):
        load_settings({"INVENTORY_EXPIRY_THRESHOLD_DAYS": "many"})


def test_settings_is_immutable():
    settings = load_settings({})
    with pytest.raises(Exception):
        settings.data_dir = Path("/tmp")


def test_forecast_hyperparameters_come_from_configuration():
    forecast = load_settings({}).forecast

    assert forecast.epochs == 100
    assert forecast.batch_size == 16
    assert forecast.window_size == 12
    assert forecast.horizon == 6
    assert forecast.lstm_units == 64
    assert forecast.backtest_folds == 5
    assert forecast.min_train_sequences == 12
    assert forecast.random_seed == 42
    assert forecast.validation_split == 0.1
    assert forecast.interval_lower < forecast.interval_upper
    assert forecast.artifact_dir == load_settings({}).data_dir / "models"


def test_forecast_settings_follow_the_environment(tmp_path):
    settings = load_settings(
        {
            "INVENTORY_DATA_DIR": str(tmp_path),
            "INVENTORY_FORECAST_EPOCHS": "3",
            "INVENTORY_FORECAST_HORIZON": "12",
            "INVENTORY_FORECAST_BACKTEST_FOLDS": "2",
            "INVENTORY_FORECAST_RANDOM_SEED": "0",
            "INVENTORY_FORECAST_INTERVAL_LOWER": "0.1",
            "INVENTORY_FORECAST_INTERVAL_UPPER": "0.9",
            "INVENTORY_FORECAST_ARTIFACT_DIR": str(tmp_path / "artefacts"),
        }
    )

    assert settings.forecast.epochs == 3
    assert settings.forecast.horizon == 12
    assert settings.forecast.backtest_folds == 2
    assert settings.forecast.random_seed == 0
    assert settings.forecast.interval_lower == 0.1
    assert settings.forecast.artifact_dir == tmp_path / "artefacts"


def test_unusable_forecast_settings_are_rejected():
    with pytest.raises(ValidationError):
        load_settings({"INVENTORY_FORECAST_EPOCHS": "0"})
    with pytest.raises(ValidationError):
        load_settings({"INVENTORY_FORECAST_VALIDATION_SPLIT": "1.5"})
    with pytest.raises(ValidationError):
        load_settings({"INVENTORY_FORECAST_INTERVAL_LOWER": "0.95",
                       "INVENTORY_FORECAST_INTERVAL_UPPER": "0.05"})
