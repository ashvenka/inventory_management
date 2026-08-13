from __future__ import annotations

from datetime import date, timedelta

import pytest

from conftest import movement_count, movements_for, quantity_of
from inventory_management.db.models import MovementType
from inventory_management.errors import PermissionDenied
from inventory_management.services.writeoff import write_off_expired


def test_writing_off_zeroes_expired_stock_and_logs_the_actor(database, manager, catalogue):
    result = write_off_expired(database, manager, date.today())

    assert [line.product_id for line in result.lines] == ["P3"]
    assert result.total_units == 12
    assert result.total_value == pytest.approx(36.0)
    assert quantity_of(database, "P3") == 0

    movement = movements_for(database, "P3")[-1]
    assert movement.movement_type == MovementType.WRITE_OFF
    assert movement.quantity_change == -12
    assert movement.quantity_before == 12
    assert movement.quantity_after == 0
    assert movement.actor_user_id == manager.id


def test_sellable_stock_is_never_written_off(database, manager, catalogue):
    write_off_expired(database, manager, date.today())

    assert quantity_of(database, "P1") == 100
    assert quantity_of(database, "P2") == 40


def test_writing_off_twice_is_a_no_op(database, manager, catalogue):
    write_off_expired(database, manager, date.today())
    before = movement_count(database)
    result = write_off_expired(database, manager, date.today())

    assert result.lines == []
    assert movement_count(database) == before


def test_a_write_off_can_be_limited_to_selected_products(database, manager, catalogue, expiry_dates):
    cutoff = date.today() + timedelta(days=20)
    result = write_off_expired(database, manager, cutoff, product_ids=["P3"])

    assert [line.product_id for line in result.lines] == ["P3"]
    assert quantity_of(database, "P2") == 40


def test_a_role_without_write_off_permission_cannot_write_off(database, cashier, catalogue):
    before = movement_count(database)

    with pytest.raises(PermissionDenied):
        write_off_expired(database, cashier, date.today())

    assert quantity_of(database, "P3") == 12
    assert movement_count(database) == before
