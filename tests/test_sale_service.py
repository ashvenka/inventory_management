from __future__ import annotations

from datetime import date

import pytest

from conftest import movement_count, movements_for, quantity_of
from inventory_management.db.models import MovementType
from inventory_management.errors import (
    InsufficientStockError,
    NotFoundError,
    PermissionDenied,
    ValidationError,
)
from inventory_management.services.sales import record_sale


def test_a_sale_decrements_stock_and_is_persisted(database, cashier, catalogue):
    result = record_sale(database, cashier, "P1", 4, 9.5, date(2026, 6, 15))

    assert result.quantity_before == 100
    assert result.quantity_after == 96
    assert result.total_value == pytest.approx(38.0)
    assert quantity_of(database, "P1") == 96


def test_a_sale_writes_one_ledger_row_carrying_before_after_and_actor(database, cashier, catalogue):
    record_sale(database, cashier, "P1", 4, 9.5, date(2026, 6, 15))
    movements = movements_for(database, "P1")

    assert [movement.movement_type for movement in movements] == [MovementType.IMPORT, MovementType.SALE]
    sale = movements[-1]
    assert sale.quantity_change == -4
    assert sale.quantity_before == 100
    assert sale.quantity_after == 96
    assert sale.unit_price == pytest.approx(9.5)
    assert sale.total_value == pytest.approx(38.0)
    assert sale.event_date == "2026-06-15"
    assert sale.actor_user_id == cashier.id
    assert sale.actor_username == cashier.username


def test_overselling_is_rejected_with_no_side_effects(database, cashier, catalogue):
    before = movement_count(database)

    with pytest.raises(InsufficientStockError):
        record_sale(database, cashier, "P2", 41, 25.5)

    assert quantity_of(database, "P2") == 40
    assert movement_count(database) == before


def test_selling_the_entire_stock_is_allowed(database, cashier, catalogue):
    result = record_sale(database, cashier, "P2", 40, 25.5)

    assert result.quantity_after == 0
    assert quantity_of(database, "P2") == 0


def test_a_sale_of_less_than_one_unit_is_rejected(database, cashier, catalogue):
    before = movement_count(database)

    with pytest.raises(ValidationError):
        record_sale(database, cashier, "P1", 0, 10.0)

    assert quantity_of(database, "P1") == 100
    assert movement_count(database) == before


def test_a_sale_of_an_unknown_product_is_rejected(database, cashier, catalogue):
    with pytest.raises(NotFoundError):
        record_sale(database, cashier, "GHOST", 1, 10.0)

    assert movement_count(database) == 3


def test_an_out_of_stock_product_cannot_be_sold(database, cashier, catalogue):
    with pytest.raises(InsufficientStockError):
        record_sale(database, cashier, "P4", 1, 5.0)


def test_a_role_without_billing_permission_cannot_record_a_sale(database, manager, catalogue):
    before = movement_count(database)

    with pytest.raises(PermissionDenied):
        record_sale(database, manager, "P1", 1, 10.0)

    assert quantity_of(database, "P1") == 100
    assert movement_count(database) == before
