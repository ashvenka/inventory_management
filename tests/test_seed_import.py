from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from inventory_management.db.models import MovementType
from inventory_management.db.repositories import (
    CategoryRepository,
    MovementRepository,
    ProductRepository,
    SalesRepository,
)
from inventory_management.errors import PermissionDenied
from inventory_management.services.reconcile import reconcile_stock
from inventory_management.services.seed import seed_all


def digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_seeding_imports_the_catalogue_and_the_sales_history(database, manager, seed_dir):
    report = seed_all(database, manager, seed_dir)

    products_csv = pd.read_csv(seed_dir / "products_dataset.csv")
    categories_csv = pd.read_csv(seed_dir / "categories_dataset.csv")
    sales_csv = pd.read_csv(seed_dir / "sales_with_products.csv")

    with database.connection() as connection:
        assert ProductRepository(connection).count() == len(products_csv)
        assert CategoryRepository(connection).count() == len(categories_csv)
        assert SalesRepository(connection).count() == len(sales_csv)

    assert report.products == len(products_csv)
    assert report.sales_rows == len(sales_csv)


def test_seeding_writes_an_opening_balance_movement_for_every_stocked_product(database, manager, seed_dir):
    seed_all(database, manager, seed_dir)
    products_csv = pd.read_csv(seed_dir / "products_dataset.csv")
    stocked = int((products_csv["Quantity"] > 0).sum())

    with database.connection() as connection:
        movements = MovementRepository(connection)
        assert movements.count() == stocked
        assert all(
            movement.movement_type == MovementType.IMPORT and movement.actor_user_id == manager.id
            for movement in movements.recent(limit=stocked)
        )

    assert reconcile_stock(database) == []


def test_seeded_quantities_match_the_source_file(database, manager, seed_dir):
    seed_all(database, manager, seed_dir)
    products_csv = pd.read_csv(seed_dir / "products_dataset.csv").set_index("ProductID")

    with database.connection() as connection:
        for product in ProductRepository(connection).list_all():
            assert product.quantity == int(products_csv.loc[product.product_id, "Quantity"])
            assert product.category_name is not None


def test_seeding_is_idempotent(database, manager, seed_dir):
    seed_all(database, manager, seed_dir)
    with database.connection() as connection:
        movements_after_first = MovementRepository(connection).count()

    second = seed_all(database, manager, seed_dir)

    assert second.products_skipped is True
    assert second.sales_skipped is True
    with database.connection() as connection:
        assert MovementRepository(connection).count() == movements_after_first
        assert ProductRepository(connection).count() == 30


def test_seeding_never_writes_to_the_seed_files(database, manager, seed_dir):
    before = {path.name: digest(path) for path in sorted(seed_dir.glob("*.csv"))}

    seed_all(database, manager, seed_dir)

    after = {path.name: digest(path) for path in sorted(seed_dir.glob("*.csv"))}
    assert before == after
    assert set(before) == {
        "categories_dataset.csv",
        "products_dataset.csv",
        "sales_with_products.csv",
    }


def test_seeding_requires_a_stock_managing_role(database, cashier, seed_dir):
    with pytest.raises(PermissionDenied):
        seed_all(database, cashier, seed_dir)

    with database.connection() as connection:
        assert ProductRepository(connection).count() == 0
