from __future__ import annotations

import sqlite3

import pytest

from inventory_management.db.engine import Database
from inventory_management.db.migrations import status, upgrade

EXPECTED_TABLES = {
    "categories",
    "products",
    "stock_movements",
    "users",
    "sales_history",
    "forecast_models",
    "forecast_evaluations",
}


def table_names(database: Database) -> set[str]:
    with database.connection() as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {row[0] for row in rows}


def test_upgrade_creates_every_table_and_is_idempotent(tmp_path):
    database = Database(tmp_path / "inventory.db")

    first = upgrade(database)
    second = upgrade(database)

    assert EXPECTED_TABLES.issubset(table_names(database))
    assert first, "the first upgrade should apply at least one migration"
    assert second == []
    assert all(applied for _, applied in status(database))


def test_reference_categories_are_seeded(database):
    with database.connection() as connection:
        count = connection.execute("SELECT COUNT(*) FROM categories").fetchone()[0]

    assert count > 0


def test_every_stock_movement_column_that_records_the_actor_is_mandatory(database):
    with database.connection() as connection:
        columns = {row["name"]: row for row in connection.execute("PRAGMA table_info(stock_movements)")}

    for column in ("actor_user_id", "actor_username"):
        assert columns[column]["notnull"] == 1
        assert columns[column]["dflt_value"] is None


def test_a_movement_without_an_actor_cannot_be_stored(database, manager, catalogue):
    with database.transaction() as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO stock_movements (occurred_at, movement_type, product_id, quantity_change,
                                             quantity_before, quantity_after, actor_username)
                VALUES ('2026-01-01T00:00:00+00:00', 'SALE', 'P1', -1, 100, 99, 'ghost')
                """
            )


def test_negative_stock_cannot_be_stored(database, catalogue):
    with database.transaction() as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE products SET quantity = -1 WHERE product_id = 'P1'")


def test_the_forecast_registry_records_the_version_lineage(database):
    with database.connection() as connection:
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(forecast_models)")}

    assert {
        "category",
        "product_name",
        "version",
        "status",
        "horizon",
        "window_size",
        "feature_set",
        "train_start",
        "train_end",
        "observation_count",
        "scaler_params",
        "hyperparameters",
        "interval_residuals",
        "artifact_path",
        "artifact_sha256",
        "code_version",
        "trained_at",
        "actor_user_id",
        "actor_username",
    }.issubset(columns)


FORECAST_MODEL_INSERT = """
INSERT INTO forecast_models (
    category, product_name, version, status, horizon, window_size, feature_set,
    train_start, train_end, observation_count, scaler_params, hyperparameters,
    interval_residuals, artifact_path, artifact_sha256, code_version,
    trained_at, actor_user_id, actor_username
) VALUES ('C01', 'Widget', 1, ?, 6, 12, '[]', '2015-01-31',
          '2019-12-31', 60, '{}', '{}', '[]', 'a.keras', 'sha', '2.0.0',
          '2026-01-01T00:00:00+00:00', ?, ?)
"""


def test_a_model_version_number_is_unique_per_series(database, analyst):
    with database.transaction() as connection:
        connection.execute(FORECAST_MODEL_INSERT, ("current", analyst.id, analyst.username))
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(FORECAST_MODEL_INSERT, ("current", analyst.id, analyst.username))


def test_an_unknown_model_status_cannot_be_stored(database, analyst):
    with database.transaction() as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(FORECAST_MODEL_INSERT, ("retired", analyst.id, analyst.username))


def test_an_evaluation_cannot_outlive_its_model(database):
    with database.transaction() as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO forecast_evaluations (model_id, estimator, rmse, mae, sample_count)
                VALUES (9999, 'candidate', 1.0, 1.0, 6)
                """
            )
