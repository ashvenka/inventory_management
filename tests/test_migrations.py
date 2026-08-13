from __future__ import annotations

import sqlite3

import pytest

from inventory_management.db.engine import Database
from inventory_management.db.migrations import status, upgrade

EXPECTED_TABLES = {"categories", "products", "stock_movements", "users", "sales_history"}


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
