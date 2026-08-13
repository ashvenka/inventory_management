from __future__ import annotations

from datetime import date

import pytest

from conftest import movement_count, quantity_of
from inventory_management.auth.roles import (
    Permission,
    ROLE_PERMISSIONS,
    Role,
    coerce_role,
    has_permission,
    permissions_for,
    require_permission,
)
from inventory_management.db.models import User
from inventory_management.errors import PermissionDenied, ValidationError
from inventory_management.services.restock import record_restock
from inventory_management.services.sales import record_sale
from inventory_management.services.writeoff import write_off_expired

EXPECTED_MATRIX = {
    Role.CASHIER: {
        Permission.VIEW_PRODUCTS: True,
        Permission.VIEW_VALUATION: True,
        Permission.BILL_SALE: True,
        Permission.RESTOCK: False,
        Permission.WRITE_OFF: False,
        Permission.VIEW_FORECAST: False,
    },
    Role.INVENTORY_MANAGER: {
        Permission.VIEW_PRODUCTS: True,
        Permission.VIEW_VALUATION: True,
        Permission.BILL_SALE: False,
        Permission.RESTOCK: True,
        Permission.WRITE_OFF: True,
        Permission.VIEW_FORECAST: False,
    },
    Role.ANALYST: {
        Permission.VIEW_PRODUCTS: True,
        Permission.VIEW_VALUATION: True,
        Permission.BILL_SALE: False,
        Permission.RESTOCK: False,
        Permission.WRITE_OFF: False,
        Permission.VIEW_FORECAST: True,
    },
}


@pytest.mark.parametrize("role", list(Role))
def test_every_role_has_the_expected_permissions(role):
    for permission, expected in EXPECTED_MATRIX[role].items():
        assert has_permission(role, permission) is expected
        assert (permission in permissions_for(role)) is expected


def test_every_role_is_covered_by_the_permission_map():
    assert set(ROLE_PERMISSIONS) == set(Role)


def test_an_inactive_user_holds_no_permissions():
    user = User(id=1, username="dormant", role=Role.CASHIER.value, is_active=False)

    assert has_permission(user, Permission.BILL_SALE) is False
    with pytest.raises(PermissionDenied):
        require_permission(user, Permission.BILL_SALE)


def test_an_unauthenticated_caller_holds_no_permissions():
    with pytest.raises(PermissionDenied):
        require_permission(None, Permission.VIEW_PRODUCTS)


def test_unknown_roles_are_rejected():
    with pytest.raises(ValidationError):
        coerce_role("superuser")


def test_billing_is_refused_to_non_cashiers_even_when_called_directly(
    database, manager, analyst, catalogue
):
    before = movement_count(database)

    for actor in (manager, analyst):
        with pytest.raises(PermissionDenied):
            record_sale(database, actor, "P1", 1, 10.0)

    assert quantity_of(database, "P1") == 100
    assert movement_count(database) == before


def test_restocking_is_refused_to_non_managers_even_when_called_directly(
    database, cashier, analyst, catalogue
):
    before = movement_count(database)

    for actor in (cashier, analyst):
        with pytest.raises(PermissionDenied):
            record_restock(database, actor, ["P1"], 10)

    assert quantity_of(database, "P1") == 100
    assert movement_count(database) == before


def test_writing_off_is_refused_to_non_managers_even_when_called_directly(
    database, cashier, analyst, catalogue
):
    before = movement_count(database)

    for actor in (cashier, analyst):
        with pytest.raises(PermissionDenied):
            write_off_expired(database, actor, date.today())

    assert quantity_of(database, "P3") == 12
    assert movement_count(database) == before
