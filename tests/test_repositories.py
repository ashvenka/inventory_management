from __future__ import annotations

import pytest

from inventory_management.db.models import MovementType
from inventory_management.db.repositories import MovementRepository, ProductRepository
from inventory_management.errors import InsufficientStockError, NotFoundError, ValidationError


def test_adjust_quantity_applies_a_relative_change_and_bumps_the_version(database, catalogue):
    with database.transaction() as connection:
        change = ProductRepository(connection).adjust_quantity("P1", -25)

    assert change.quantity_before == 100
    assert change.quantity_after == 75
    assert change.delta == -25
    assert change.version == 2


def test_adjust_quantity_refuses_to_drive_stock_negative(database, catalogue):
    with pytest.raises(InsufficientStockError):
        with database.transaction() as connection:
            ProductRepository(connection).adjust_quantity("P1", -101)

    with database.connection() as connection:
        assert ProductRepository(connection).require("P1").quantity == 100


def test_adjust_quantity_reports_unknown_products(database, catalogue):
    with pytest.raises(NotFoundError):
        with database.transaction() as connection:
            ProductRepository(connection).adjust_quantity("NOPE", -1)


def test_adjust_quantity_rejects_a_no_op(database, catalogue):
    with pytest.raises(ValidationError):
        with database.transaction() as connection:
            ProductRepository(connection).adjust_quantity("P1", 0)


def test_a_failed_movement_rolls_back_the_quantity_change(database, catalogue, manager):
    with pytest.raises(ValidationError):
        with database.transaction() as connection:
            products = ProductRepository(connection)
            movements = MovementRepository(connection)
            change = products.adjust_quantity("P1", -5)
            movements.record(
                product_id="P1",
                movement_type="TELEPORT",
                quantity_change=-5,
                quantity_before=change.quantity_before,
                quantity_after=change.quantity_after,
                actor_user_id=manager.id,
                actor_username=manager.username,
            )

    with database.connection() as connection:
        assert ProductRepository(connection).require("P1").quantity == 100
        assert MovementRepository(connection).derived_quantity("P1") == 100


def test_a_movement_requires_an_acting_user(database, catalogue):
    with pytest.raises(ValidationError):
        with database.transaction() as connection:
            MovementRepository(connection).record(
                product_id="P1",
                movement_type=MovementType.SALE,
                quantity_change=-1,
                quantity_before=100,
                quantity_after=99,
                actor_user_id=0,
                actor_username="",
            )


def test_expired_products_with_stock_are_listed_for_write_off(database, catalogue, expiry_dates):
    today = expiry_dates["past"]
    with database.connection() as connection:
        expired = ProductRepository(connection).list_expired(expiry_dates["near_future"])

    assert [product.product_id for product in expired] == ["P3"]
    assert today < expiry_dates["near_future"]


def test_recent_movements_are_returned_in_chronological_order(database, catalogue):
    with database.transaction() as connection:
        products = ProductRepository(connection)
        products.adjust_quantity("P1", -1)

    with database.connection() as connection:
        movements = MovementRepository(connection).recent(10)

    assert [movement.movement_type for movement in movements] == [MovementType.IMPORT] * 3
    assert [movement.id for movement in movements] == sorted(movement.id for movement in movements)
