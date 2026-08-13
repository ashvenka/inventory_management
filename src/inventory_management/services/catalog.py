from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from ..db.engine import Database
from ..db.models import Product, StockMovement
from ..db.repositories import MovementRepository, ProductRepository, SalesRepository
from ..domain.inventory import with_derived_columns

PRODUCT_FRAME_COLUMNS = [
    "ProductID",
    "ProductName",
    "CategoryID",
    "CategoryName",
    "ProductPrice",
    "ProductExpiry",
    "Quantity",
    "Version",
]

MOVEMENT_FRAME_COLUMNS = [
    "Timestamp",
    "MovementType",
    "ProductID",
    "ProductName",
    "CategoryName",
    "QuantityChange",
    "QuantityBefore",
    "QuantityAfter",
    "UnitPrice",
    "TotalValue",
    "EventDate",
    "Actor",
]


def products_frame(products: Sequence[Product]) -> pd.DataFrame:
    records = [
        {
            "ProductID": product.product_id,
            "ProductName": product.product_name,
            "CategoryID": product.category_id,
            "CategoryName": product.category_name,
            "ProductPrice": product.product_price,
            "ProductExpiry": product.product_expiry,
            "Quantity": product.quantity,
            "Version": product.version,
        }
        for product in products
    ]
    return pd.DataFrame(records, columns=PRODUCT_FRAME_COLUMNS)


def movements_frame(movements: Sequence[StockMovement]) -> pd.DataFrame:
    records = [
        {
            "Timestamp": movement.occurred_at,
            "MovementType": movement.movement_type,
            "ProductID": movement.product_id,
            "ProductName": movement.product_name,
            "CategoryName": movement.category_name,
            "QuantityChange": movement.quantity_change,
            "QuantityBefore": movement.quantity_before,
            "QuantityAfter": movement.quantity_after,
            "UnitPrice": movement.unit_price,
            "TotalValue": movement.total_value,
            "EventDate": movement.event_date,
            "Actor": movement.actor_username,
        }
        for movement in movements
    ]
    return pd.DataFrame(records, columns=MOVEMENT_FRAME_COLUMNS)


def load_products(database: Database, as_of: pd.Timestamp) -> pd.DataFrame:
    with database.connection() as connection:
        products = ProductRepository(connection).list_all()
    frame = products_frame(products)
    if frame.empty:
        frame = frame.assign(ExpiryDate=pd.NaT, TotalValue=0.0, IsExpired=False)
        return frame
    return with_derived_columns(frame, as_of)


def load_recent_movements(database: Database, limit: int = 50) -> pd.DataFrame:
    with database.connection() as connection:
        movements = MovementRepository(connection).recent(limit)
    return movements_frame(movements)


def load_sales_history(database: Database) -> pd.DataFrame:
    with database.connection() as connection:
        rows = SalesRepository(connection).all_rows()
    frame = pd.DataFrame(rows, columns=["Date", "Category", "ProductName", "Sales"])
    if frame.empty:
        return frame.set_index("Date")
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame.set_index("Date").sort_index()
