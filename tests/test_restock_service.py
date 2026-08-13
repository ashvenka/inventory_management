from __future__ import annotations

import pytest

from conftest import movement_count, movements_for, quantity_of
from inventory_management.db.models import MovementType
from inventory_management.errors import NotFoundError, PermissionDenied, ValidationError
from inventory_management.services.restock import record_restock


def test_restocking_adds_to_the_existing_quantity(database, manager, catalogue):
    result = record_restock(database, manager, ["P1"], 50)

    assert result.updated_count == 1
    assert result.lines[0].quantity_before == 100
    assert result.lines[0].quantity_after == 150
    assert quantity_of(database, "P1") == 150


def test_restocking_leaves_unselected_products_untouched(database, manager, catalogue):
    record_restock(database, manager, ["P1", "P4"], 10)

    assert quantity_of(database, "P1") == 110
    assert quantity_of(database, "P4") == 10
    assert quantity_of(database, "P2") == 40
    assert quantity_of(database, "P3") == 12


def test_each_restocked_product_appends_one_ledger_row(database, manager, catalogue):
    before = movement_count(database)
    record_restock(database, manager, ["P1", "P2"], 10)

    assert movement_count(database) == before + 2
    movements = movements_for(database, "P1")
    assert movements[-1].movement_type == MovementType.RESTOCK
    assert movements[-1].quantity_change == 10
    assert movements[-1].actor_username == manager.username
    assert movements[0].movement_type == MovementType.IMPORT


def test_an_empty_selection_is_rejected(database, manager, catalogue):
    before = movement_count(database)

    with pytest.raises(ValidationError):
        record_restock(database, manager, [], 10)

    assert movement_count(database) == before


def test_a_non_positive_quantity_is_rejected(database, manager, catalogue):
    with pytest.raises(ValidationError):
        record_restock(database, manager, ["P1"], 0)

    assert quantity_of(database, "P1") == 100


def test_an_entirely_unknown_selection_is_rejected_without_changes(database, manager, catalogue):
    before = movement_count(database)

    with pytest.raises(NotFoundError):
        record_restock(database, manager, ["GHOST"], 10)

    assert movement_count(database) == before


def test_unknown_products_in_a_mixed_selection_are_skipped(database, manager, catalogue):
    result = record_restock(database, manager, ["GHOST", "P1"], 5)

    assert [line.product_id for line in result.lines] == ["P1"]
    assert quantity_of(database, "P1") == 105


def test_a_role_without_restock_permission_cannot_restock(database, cashier, catalogue):
    before = movement_count(database)

    with pytest.raises(PermissionDenied):
        record_restock(database, cashier, ["P1"], 10)

    assert quantity_of(database, "P1") == 100
    assert movement_count(database) == before
