from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence

from ..auth.roles import Role, coerce_role
from ..clock import timestamp
from ..errors import InsufficientStockError, NotFoundError, ValidationError
from .models import Category, MovementType, Product, QuantityChange, StockMovement, User

PRODUCT_SELECT = """
SELECT p.product_id, p.product_name, p.category_id, c.category_name,
       p.product_price, p.product_expiry, p.quantity, p.version
FROM products AS p
LEFT JOIN categories AS c ON c.category_id = p.category_id
"""

MOVEMENT_SELECT = """
SELECT id, occurred_at, movement_type, product_id, product_name, category_name,
       quantity_change, quantity_before, quantity_after, unit_price, total_value,
       event_date, actor_user_id, actor_username
FROM stock_movements
"""


def _product(row: sqlite3.Row) -> Product:
    return Product(
        product_id=row["product_id"],
        product_name=row["product_name"],
        category_id=row["category_id"],
        category_name=row["category_name"],
        product_price=float(row["product_price"]),
        product_expiry=row["product_expiry"],
        quantity=int(row["quantity"]),
        version=int(row["version"]),
    )


def _movement(row: sqlite3.Row) -> StockMovement:
    return StockMovement(
        id=int(row["id"]),
        occurred_at=row["occurred_at"],
        movement_type=row["movement_type"],
        product_id=row["product_id"],
        product_name=row["product_name"],
        category_name=row["category_name"],
        quantity_change=int(row["quantity_change"]),
        quantity_before=int(row["quantity_before"]),
        quantity_after=int(row["quantity_after"]),
        unit_price=None if row["unit_price"] is None else float(row["unit_price"]),
        total_value=None if row["total_value"] is None else float(row["total_value"]),
        event_date=row["event_date"],
        actor_user_id=int(row["actor_user_id"]),
        actor_username=row["actor_username"],
    )


class CategoryRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def upsert(self, category_id: str, category_name: str) -> None:
        self.connection.execute(
            """
            INSERT INTO categories (category_id, category_name) VALUES (?, ?)
            ON CONFLICT (category_id) DO UPDATE SET category_name = excluded.category_name
            """,
            (category_id, category_name),
        )

    def count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM categories").fetchone()[0])

    def list_all(self) -> list[Category]:
        rows = self.connection.execute(
            "SELECT category_id, category_name FROM categories ORDER BY category_id"
        ).fetchall()
        return [Category(category_id=row[0], category_name=row[1]) for row in rows]

    def name_by_id(self) -> dict[str, str]:
        return {category.category_id: category.category_name for category in self.list_all()}


class ProductRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def get(self, product_id: str) -> Product | None:
        row = self.connection.execute(
            f"{PRODUCT_SELECT} WHERE p.product_id = ?", (product_id,)
        ).fetchone()
        return None if row is None else _product(row)

    def require(self, product_id: str) -> Product:
        product = self.get(product_id)
        if product is None:
            raise NotFoundError("Product is no longer available in the catalogue.")
        return product

    def list_all(self) -> list[Product]:
        rows = self.connection.execute(f"{PRODUCT_SELECT} ORDER BY p.product_id").fetchall()
        return [_product(row) for row in rows]

    def list_expired(self, as_of: str) -> list[Product]:
        rows = self.connection.execute(
            f"""
            {PRODUCT_SELECT}
            WHERE p.product_expiry IS NOT NULL AND p.product_expiry < ? AND p.quantity > 0
            ORDER BY p.product_id
            """,
            (str(as_of),),
        ).fetchall()
        return [_product(row) for row in rows]

    def count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM products").fetchone()[0])

    def insert(
        self,
        product_id: str,
        product_name: str,
        category_id: str | None,
        product_price: float,
        product_expiry: str | None,
        quantity: int = 0,
    ) -> None:
        if quantity < 0:
            raise ValidationError("Opening quantity must not be negative.")
        now = timestamp()
        self.connection.execute(
            """
            INSERT INTO products (product_id, product_name, category_id, product_price,
                                  product_expiry, quantity, version, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (product_id, product_name, category_id, product_price, product_expiry, quantity, now, now),
        )

    def adjust_quantity(self, product_id: str, delta: int) -> QuantityChange:
        delta = int(delta)
        if delta == 0:
            raise ValidationError("A stock movement must change the quantity on hand.")
        cursor = self.connection.execute(
            """
            UPDATE products
            SET quantity = quantity + ?, version = version + 1, updated_at = ?
            WHERE product_id = ? AND quantity + ? >= 0
            """,
            (delta, timestamp(), product_id, delta),
        )
        if cursor.rowcount == 0:
            row = self.connection.execute(
                "SELECT quantity FROM products WHERE product_id = ?", (product_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError("Product is no longer available in the catalogue.")
            available = int(row[0])
            raise InsufficientStockError(
                f"Only {available} unit(s) in stock; cannot apply a change of {delta}."
            )
        row = self.connection.execute(
            "SELECT quantity, version FROM products WHERE product_id = ?", (product_id,)
        ).fetchone()
        quantity_after = int(row[0])
        return QuantityChange(
            product_id=product_id,
            quantity_before=quantity_after - delta,
            quantity_after=quantity_after,
            version=int(row[1]),
        )


class MovementRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def record(
        self,
        *,
        product_id: str,
        movement_type: str,
        quantity_change: int,
        quantity_before: int,
        quantity_after: int,
        actor_user_id: int,
        actor_username: str,
        product_name: str | None = None,
        category_name: str | None = None,
        unit_price: float | None = None,
        total_value: float | None = None,
        event_date: str | None = None,
        occurred_at: str | None = None,
    ) -> int:
        if movement_type not in MovementType.ALL:
            raise ValidationError(f"Unknown movement type {movement_type!r}.")
        if not actor_user_id or not actor_username:
            raise ValidationError("Every stock movement must record the acting user.")
        cursor = self.connection.execute(
            """
            INSERT INTO stock_movements (
                occurred_at, movement_type, product_id, product_name, category_name,
                quantity_change, quantity_before, quantity_after, unit_price, total_value,
                event_date, actor_user_id, actor_username
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                occurred_at or timestamp(),
                movement_type,
                product_id,
                product_name,
                category_name,
                int(quantity_change),
                int(quantity_before),
                int(quantity_after),
                unit_price,
                total_value,
                None if event_date is None else str(event_date),
                int(actor_user_id),
                actor_username,
            ),
        )
        return int(cursor.lastrowid)

    def count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM stock_movements").fetchone()[0])

    def recent(self, limit: int = 50) -> list[StockMovement]:
        rows = self.connection.execute(
            f"{MOVEMENT_SELECT} ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [_movement(row) for row in reversed(rows)]

    def for_product(self, product_id: str) -> list[StockMovement]:
        rows = self.connection.execute(
            f"{MOVEMENT_SELECT} WHERE product_id = ? ORDER BY id", (product_id,)
        ).fetchall()
        return [_movement(row) for row in rows]

    def derived_quantity(self, product_id: str) -> int:
        row = self.connection.execute(
            "SELECT COALESCE(SUM(quantity_change), 0) FROM stock_movements WHERE product_id = ?",
            (product_id,),
        ).fetchone()
        return int(row[0])

    def derived_quantities(self) -> dict[str, int]:
        rows = self.connection.execute(
            """
            SELECT p.product_id, COALESCE(SUM(m.quantity_change), 0)
            FROM products AS p
            LEFT JOIN stock_movements AS m ON m.product_id = p.product_id
            GROUP BY p.product_id
            """
        ).fetchall()
        return {row[0]: int(row[1]) for row in rows}


class UserRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def create(self, username: str, password_hash: str, role: Role | str) -> User:
        resolved = coerce_role(role)
        cursor = self.connection.execute(
            """
            INSERT INTO users (username, password_hash, role, is_active, created_at)
            VALUES (?, ?, ?, 1, ?)
            """,
            (username, password_hash, resolved.value, timestamp()),
        )
        return User(
            id=int(cursor.lastrowid),
            username=username,
            role=resolved.value,
            is_active=True,
            password_hash=password_hash,
        )

    def get_by_username(self, username: str) -> User | None:
        row = self.connection.execute(
            "SELECT id, username, password_hash, role, is_active FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        if row is None:
            return None
        return User(
            id=int(row["id"]),
            username=row["username"],
            role=row["role"],
            is_active=bool(row["is_active"]),
            password_hash=row["password_hash"],
        )

    def require_by_username(self, username: str) -> User:
        user = self.get_by_username(username)
        if user is None:
            raise NotFoundError(f"No user named {username!r} exists.")
        return user

    def count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def set_active(self, username: str, is_active: bool) -> None:
        self.connection.execute(
            "UPDATE users SET is_active = ? WHERE username = ?",
            (1 if is_active else 0, username),
        )


class SalesRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM sales_history").fetchone()[0])

    def bulk_insert(self, records: Iterable[Sequence[object]]) -> int:
        rows = [tuple(record) for record in records]
        if not rows:
            return 0
        self.connection.executemany(
            """
            INSERT INTO sales_history (observed_on, category, product_name, sales)
            VALUES (?, ?, ?, ?)
            """,
            rows,
        )
        return len(rows)

    def all_rows(self) -> list[tuple[str, str, str, float]]:
        rows = self.connection.execute(
            """
            SELECT observed_on, category, product_name, sales
            FROM sales_history
            ORDER BY observed_on, category, product_name
            """
        ).fetchall()
        return [(row[0], row[1], row[2], float(row[3])) for row in rows]
