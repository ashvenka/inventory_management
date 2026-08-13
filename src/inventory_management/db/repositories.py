from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence

from ..auth.roles import Role, coerce_role
from ..clock import timestamp
from ..errors import InsufficientStockError, NotFoundError, ValidationError
from .models import (
    Category,
    Estimator,
    ForecastEvaluation,
    ForecastModel,
    ModelStatus,
    MovementType,
    Product,
    QuantityChange,
    StockMovement,
    User,
)

PRODUCT_SELECT = """
SELECT p.product_id, p.product_name, p.category_id, c.category_name,
       p.product_price, p.product_expiry, p.quantity, p.version
FROM products AS p
LEFT JOIN categories AS c ON c.category_id = p.category_id
"""

FORECAST_MODEL_SELECT = """
SELECT id, category, product_name, version, status, horizon, window_size, feature_set,
       train_start, train_end, observation_count, scaler_params, hyperparameters,
       interval_residuals, artifact_path, artifact_sha256, code_version, trained_at,
       actor_user_id, actor_username
FROM forecast_models
"""

FORECAST_EVALUATION_SELECT = """
SELECT id, model_id, estimator, fold_index, train_end, test_start, test_end,
       rmse, mae, mape, sample_count
FROM forecast_evaluations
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


def _forecast_model(row: sqlite3.Row) -> ForecastModel:
    return ForecastModel(
        id=int(row["id"]),
        category=row["category"],
        product_name=row["product_name"],
        version=int(row["version"]),
        status=row["status"],
        horizon=int(row["horizon"]),
        window_size=int(row["window_size"]),
        feature_set=tuple(json.loads(row["feature_set"])),
        train_start=row["train_start"],
        train_end=row["train_end"],
        observation_count=int(row["observation_count"]),
        scaler_params=json.loads(row["scaler_params"]),
        hyperparameters=json.loads(row["hyperparameters"]),
        interval_residuals=json.loads(row["interval_residuals"]),
        artifact_path=row["artifact_path"],
        artifact_sha256=row["artifact_sha256"],
        code_version=row["code_version"],
        trained_at=row["trained_at"],
        actor_user_id=int(row["actor_user_id"]),
        actor_username=row["actor_username"],
    )


def _forecast_evaluation(row: sqlite3.Row) -> ForecastEvaluation:
    return ForecastEvaluation(
        id=int(row["id"]),
        model_id=int(row["model_id"]),
        estimator=row["estimator"],
        fold_index=None if row["fold_index"] is None else int(row["fold_index"]),
        train_end=row["train_end"],
        test_start=row["test_start"],
        test_end=row["test_end"],
        rmse=float(row["rmse"]),
        mae=float(row["mae"]),
        mape=None if row["mape"] is None else float(row["mape"]),
        sample_count=int(row["sample_count"]),
    )


class ForecastModelRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def next_version(self, category: str, product_name: str) -> int:
        row = self.connection.execute(
            """
            SELECT COALESCE(MAX(version), 0) FROM forecast_models
            WHERE category = ? AND product_name = ?
            """,
            (category, product_name),
        ).fetchone()
        return int(row[0]) + 1

    def register(
        self,
        *,
        category: str,
        product_name: str,
        horizon: int,
        window_size: int,
        feature_set: Sequence[str],
        train_start: str,
        train_end: str,
        observation_count: int,
        scaler_params: dict,
        hyperparameters: dict,
        interval_residuals: Sequence[Sequence[float]],
        artifact_path: str,
        artifact_sha256: str,
        code_version: str,
        actor_user_id: int,
        actor_username: str,
        trained_at: str | None = None,
        version: int | None = None,
    ) -> ForecastModel:
        if not actor_user_id or not actor_username:
            raise ValidationError("Every registered model version must record the acting user.")
        if observation_count < 1:
            raise ValidationError("A model version must be trained on at least one observation.")
        version = self.next_version(category, product_name) if version is None else int(version)
        self.connection.execute(
            """
            UPDATE forecast_models SET status = ?
            WHERE category = ? AND product_name = ? AND status = ?
            """,
            (ModelStatus.SUPERSEDED, category, product_name, ModelStatus.CURRENT),
        )
        cursor = self.connection.execute(
            """
            INSERT INTO forecast_models (
                category, product_name, version, status, horizon, window_size, feature_set,
                train_start, train_end, observation_count, scaler_params, hyperparameters,
                interval_residuals, artifact_path, artifact_sha256, code_version, trained_at,
                actor_user_id, actor_username
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                category,
                product_name,
                version,
                ModelStatus.CURRENT,
                int(horizon),
                int(window_size),
                json.dumps(list(feature_set)),
                str(train_start),
                str(train_end),
                int(observation_count),
                json.dumps(scaler_params),
                json.dumps(hyperparameters),
                json.dumps([list(pair) for pair in interval_residuals]),
                str(artifact_path),
                artifact_sha256,
                code_version,
                trained_at or timestamp(),
                int(actor_user_id),
                actor_username,
            ),
        )
        return self.require(int(cursor.lastrowid))

    def get(self, model_id: int) -> ForecastModel | None:
        row = self.connection.execute(
            f"{FORECAST_MODEL_SELECT} WHERE id = ?", (int(model_id),)
        ).fetchone()
        return None if row is None else _forecast_model(row)

    def require(self, model_id: int) -> ForecastModel:
        model = self.get(model_id)
        if model is None:
            raise NotFoundError(f"No forecast model with id {model_id} exists.")
        return model

    def current_for(self, category: str, product_name: str) -> ForecastModel | None:
        row = self.connection.execute(
            f"""
            {FORECAST_MODEL_SELECT}
            WHERE category = ? AND product_name = ? AND status = ?
            ORDER BY version DESC LIMIT 1
            """,
            (category, product_name, ModelStatus.CURRENT),
        ).fetchone()
        return None if row is None else _forecast_model(row)

    def history_for(self, category: str, product_name: str) -> list[ForecastModel]:
        rows = self.connection.execute(
            f"{FORECAST_MODEL_SELECT} WHERE category = ? AND product_name = ? ORDER BY version",
            (category, product_name),
        ).fetchall()
        return [_forecast_model(row) for row in rows]


class ForecastEvaluationRepository:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def record_many(self, model_id: int, evaluations: Iterable[dict]) -> int:
        rows = []
        for evaluation in evaluations:
            estimator = evaluation["estimator"]
            if not estimator:
                raise ValidationError("Every evaluation row must name the estimator it scores.")
            rows.append(
                (
                    int(model_id),
                    estimator,
                    evaluation.get("fold_index"),
                    evaluation.get("train_end"),
                    evaluation.get("test_start"),
                    evaluation.get("test_end"),
                    float(evaluation["rmse"]),
                    float(evaluation["mae"]),
                    None if evaluation.get("mape") is None else float(evaluation["mape"]),
                    int(evaluation["sample_count"]),
                )
            )
        if not rows:
            return 0
        self.connection.executemany(
            """
            INSERT INTO forecast_evaluations (
                model_id, estimator, fold_index, train_end, test_start, test_end,
                rmse, mae, mape, sample_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        return len(rows)

    def for_model(self, model_id: int) -> list[ForecastEvaluation]:
        rows = self.connection.execute(
            f"""
            {FORECAST_EVALUATION_SELECT}
            WHERE model_id = ?
            ORDER BY estimator, fold_index IS NULL, fold_index
            """,
            (int(model_id),),
        ).fetchall()
        return [_forecast_evaluation(row) for row in rows]

    def aggregates_for(self, model_id: int) -> dict[str, ForecastEvaluation]:
        return {
            evaluation.estimator: evaluation
            for evaluation in self.for_model(model_id)
            if evaluation.is_aggregate
        }

    def estimators(self) -> tuple[str, ...]:
        return (
            Estimator.CANDIDATE,
            Estimator.NAIVE,
            Estimator.SEASONAL_NAIVE,
            Estimator.MOVING_AVERAGE,
        )
