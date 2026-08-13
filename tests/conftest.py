from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from inventory_management.auth.roles import Role
from inventory_management.db.engine import Database
from inventory_management.db.migrations import upgrade
from inventory_management.db.models import MovementType, User
from inventory_management.db.repositories import MovementRepository, ProductRepository, UserRepository

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER_HASH = "$2b$12$placeholder.hash.used.by.tests.only"


def create_user(database: Database, username: str, role: Role) -> User:
    with database.transaction() as connection:
        return UserRepository(connection).create(username, PLACEHOLDER_HASH, role)


def create_product(
    database: Database,
    actor: User,
    product_id: str,
    product_name: str,
    category_id: str,
    product_price: float,
    product_expiry: str | None,
    quantity: int,
) -> None:
    with database.transaction() as connection:
        products = ProductRepository(connection)
        movements = MovementRepository(connection)
        products.insert(
            product_id=product_id,
            product_name=product_name,
            category_id=category_id,
            product_price=product_price,
            product_expiry=product_expiry,
            quantity=0,
        )
        if quantity <= 0:
            return
        change = products.adjust_quantity(product_id, quantity)
        movements.record(
            product_id=product_id,
            movement_type=MovementType.IMPORT,
            quantity_change=quantity,
            quantity_before=change.quantity_before,
            quantity_after=change.quantity_after,
            product_name=product_name,
            unit_price=product_price,
            total_value=quantity * product_price,
            actor_user_id=actor.id,
            actor_username=actor.username,
        )


def quantity_of(database: Database, product_id: str) -> int:
    with database.connection() as connection:
        return ProductRepository(connection).require(product_id).quantity


def movement_count(database: Database) -> int:
    with database.connection() as connection:
        return MovementRepository(connection).count()


def movements_for(database: Database, product_id: str):
    with database.connection() as connection:
        return MovementRepository(connection).for_product(product_id)


@pytest.fixture
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture
def seed_dir() -> Path:
    return PROJECT_ROOT / "data" / "seed"


@pytest.fixture
def database(tmp_path) -> Database:
    instance = Database(tmp_path / "inventory.db")
    upgrade(instance)
    return instance


@pytest.fixture
def manager(database) -> User:
    return create_user(database, "morgan", Role.INVENTORY_MANAGER)


@pytest.fixture
def cashier(database) -> User:
    return create_user(database, "casey", Role.CASHIER)


@pytest.fixture
def analyst(database) -> User:
    return create_user(database, "avery", Role.ANALYST)


@pytest.fixture
def expiry_dates() -> dict[str, str]:
    today = date.today()
    return {
        "far_future": (today + timedelta(days=365)).isoformat(),
        "near_future": (today + timedelta(days=10)).isoformat(),
        "past": (today - timedelta(days=5)).isoformat(),
    }


@pytest.fixture
def catalogue(database, manager, expiry_dates) -> dict[str, int]:
    create_product(database, manager, "P1", "Widget", "C01", 10.0, expiry_dates["far_future"], 100)
    create_product(database, manager, "P2", "Gadget", "C01", 25.5, expiry_dates["near_future"], 40)
    create_product(database, manager, "P3", "Old Yogurt", "C02", 3.0, expiry_dates["past"], 12)
    create_product(database, manager, "P4", "Empty Shelf", "C02", 5.0, None, 0)
    return {"P1": 100, "P2": 40, "P3": 12, "P4": 0}
