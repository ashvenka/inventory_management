from __future__ import annotations

from enum import Enum

from ..errors import PermissionDenied, ValidationError


class Role(str, Enum):
    CASHIER = "cashier"
    INVENTORY_MANAGER = "inventory_manager"
    ANALYST = "analyst"


class Permission(str, Enum):
    VIEW_PRODUCTS = "view_products"
    VIEW_VALUATION = "view_valuation"
    BILL_SALE = "bill_sale"
    RESTOCK = "restock"
    WRITE_OFF = "write_off"
    VIEW_FORECAST = "view_forecast"


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.CASHIER: frozenset(
        {Permission.VIEW_PRODUCTS, Permission.VIEW_VALUATION, Permission.BILL_SALE}
    ),
    Role.INVENTORY_MANAGER: frozenset(
        {
            Permission.VIEW_PRODUCTS,
            Permission.VIEW_VALUATION,
            Permission.RESTOCK,
            Permission.WRITE_OFF,
        }
    ),
    Role.ANALYST: frozenset(
        {Permission.VIEW_PRODUCTS, Permission.VIEW_VALUATION, Permission.VIEW_FORECAST}
    ),
}


def coerce_role(value: object) -> Role:
    if isinstance(value, Role):
        return value
    try:
        return Role(str(value))
    except ValueError as exc:
        raise ValidationError(f"Unknown role {value!r}.") from exc


def permissions_for(role: object) -> frozenset[Permission]:
    return ROLE_PERMISSIONS[coerce_role(role)]


def has_permission(user_or_role: object, permission: Permission) -> bool:
    role_value = getattr(user_or_role, "role", user_or_role)
    if getattr(user_or_role, "is_active", True) is False:
        return False
    return permission in permissions_for(role_value)


def require_permission(user: object, permission: Permission) -> None:
    if user is None:
        raise PermissionDenied(f"Authentication is required for {permission.value}.")
    if not has_permission(user, permission):
        role_value = getattr(user, "role", user)
        raise PermissionDenied(
            f"Role {getattr(role_value, 'value', role_value)} is not permitted to {permission.value}."
        )
