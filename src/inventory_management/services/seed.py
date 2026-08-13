from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..auth.roles import Permission, require_permission
from ..config import get_settings
from ..db.engine import Database
from ..db.models import MovementType, User
from ..db.repositories import (
    CategoryRepository,
    MovementRepository,
    ProductRepository,
    SalesRepository,
)
from ..errors import ValidationError

CATEGORIES_FILE = "categories_dataset.csv"
PRODUCTS_FILE = "products_dataset.csv"
SALES_FILE = "sales_with_products.csv"


@dataclass(frozen=True)
class SeedReport:
    categories: int = 0
    products: int = 0
    opening_movements: int = 0
    sales_rows: int = 0
    products_skipped: bool = False
    sales_skipped: bool = False

    @property
    def message(self) -> str:
        parts = [
            f"{self.categories} categories",
            f"{self.products} products",
            f"{self.sales_rows} sales rows",
        ]
        if self.products_skipped:
            parts.append("products already present, left untouched")
        if self.sales_skipped:
            parts.append("sales history already present, left untouched")
        return "Seeded " + ", ".join(parts) + "."


def resolve_seed_dir(seed_dir: Path | str | None = None) -> Path:
    resolved = Path(seed_dir) if seed_dir is not None else get_settings().seed_dir
    if not resolved.is_dir():
        raise ValidationError(f"Seed directory {resolved} does not exist.")
    return resolved


def _read_seed_csv(seed_dir: Path, name: str, **kwargs) -> pd.DataFrame:
    path = seed_dir / name
    if not path.is_file():
        raise ValidationError(f"Seed file {path} is missing.")
    return pd.read_csv(path, **kwargs)


def seed_categories(database: Database, seed_dir: Path) -> int:
    frame = _read_seed_csv(seed_dir, CATEGORIES_FILE)
    with database.transaction() as connection:
        categories = CategoryRepository(connection)
        for record in frame.to_dict("records"):
            categories.upsert(str(record["CategoryID"]), str(record["CategoryName"]))
    return len(frame)


def seed_products(database: Database, actor: User, seed_dir: Path) -> tuple[int, int, bool]:
    frame = _read_seed_csv(seed_dir, PRODUCTS_FILE)
    inserted = 0
    opening_movements = 0

    with database.transaction() as connection:
        products = ProductRepository(connection)
        movements = MovementRepository(connection)
        categories = CategoryRepository(connection)
        if products.count() > 0:
            return 0, 0, True
        names = categories.name_by_id()
        for record in frame.to_dict("records"):
            product_id = str(record["ProductID"])
            category_id = str(record["CategoryID"])
            opening_quantity = int(record["Quantity"])
            expiry = record["ProductExpiry"]
            products.insert(
                product_id=product_id,
                product_name=str(record["ProductName"]),
                category_id=category_id,
                product_price=float(record["ProductPrice"]),
                product_expiry=None if pd.isna(expiry) else str(expiry),
                quantity=0,
            )
            inserted += 1
            if opening_quantity <= 0:
                continue
            change = products.adjust_quantity(product_id, opening_quantity)
            movements.record(
                product_id=product_id,
                movement_type=MovementType.IMPORT,
                quantity_change=opening_quantity,
                quantity_before=change.quantity_before,
                quantity_after=change.quantity_after,
                product_name=str(record["ProductName"]),
                category_name=names.get(category_id),
                unit_price=float(record["ProductPrice"]),
                total_value=opening_quantity * float(record["ProductPrice"]),
                event_date=None,
                actor_user_id=actor.id,
                actor_username=actor.username,
            )
            opening_movements += 1

    return inserted, opening_movements, False


def seed_sales_history(database: Database, seed_dir: Path) -> tuple[int, bool]:
    with database.connection() as connection:
        if SalesRepository(connection).count() > 0:
            return 0, True

    frame = _read_seed_csv(seed_dir, SALES_FILE, parse_dates=["Date"])
    records = [
        (row.Date.date().isoformat(), str(row.Category), str(row.ProductName), float(row.Sales))
        for row in frame.itertuples(index=False)
    ]
    with database.transaction() as connection:
        inserted = SalesRepository(connection).bulk_insert(records)
    return inserted, False


def seed_all(database: Database, actor: User, seed_dir: Path | str | None = None) -> SeedReport:
    require_permission(actor, Permission.RESTOCK)
    resolved = resolve_seed_dir(seed_dir)
    categories = seed_categories(database, resolved)
    products, opening_movements, products_skipped = seed_products(database, actor, resolved)
    sales_rows, sales_skipped = seed_sales_history(database, resolved)
    return SeedReport(
        categories=categories,
        products=products,
        opening_movements=opening_movements,
        sales_rows=sales_rows,
        products_skipped=products_skipped,
        sales_skipped=sales_skipped,
    )
