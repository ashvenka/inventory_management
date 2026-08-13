from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ..auth.roles import Role, coerce_role


class MovementType:
    SALE = "SALE"
    RESTOCK = "RESTOCK"
    WRITE_OFF = "WRITE_OFF"
    IMPORT = "IMPORT"

    ALL = ("SALE", "RESTOCK", "WRITE_OFF", "IMPORT")


@dataclass(frozen=True)
class Category:
    category_id: str
    category_name: str


@dataclass(frozen=True)
class Product:
    product_id: str
    product_name: str
    category_id: str | None
    category_name: str | None
    product_price: float
    product_expiry: date | None
    quantity: int
    version: int


@dataclass(frozen=True)
class QuantityChange:
    product_id: str
    quantity_before: int
    quantity_after: int
    version: int

    @property
    def delta(self) -> int:
        return self.quantity_after - self.quantity_before


@dataclass(frozen=True)
class StockMovement:
    id: int
    occurred_at: str
    movement_type: str
    product_id: str
    product_name: str | None
    category_name: str | None
    quantity_change: int
    quantity_before: int
    quantity_after: int
    unit_price: float | None
    total_value: float | None
    event_date: str | None
    actor_user_id: int
    actor_username: str


class ModelStatus:
    CURRENT = "current"
    SUPERSEDED = "superseded"


class Estimator:
    CANDIDATE = "candidate"
    NAIVE = "naive"
    SEASONAL_NAIVE = "seasonal_naive"
    MOVING_AVERAGE = "moving_average"


@dataclass(frozen=True)
class ForecastModel:
    id: int
    category: str
    product_name: str
    version: int
    status: str
    horizon: int
    window_size: int
    feature_set: tuple[str, ...]
    train_start: str
    train_end: str
    observation_count: int
    scaler_params: dict
    hyperparameters: dict
    interval_residuals: list
    artifact_path: str
    artifact_sha256: str
    code_version: str
    trained_at: str
    actor_user_id: int
    actor_username: str


@dataclass(frozen=True)
class ForecastEvaluation:
    id: int
    model_id: int
    estimator: str
    fold_index: int | None
    train_end: str | None
    test_start: str | None
    test_end: str | None
    rmse: float
    mae: float
    mape: float | None
    sample_count: int

    @property
    def is_aggregate(self) -> bool:
        return self.fold_index is None


@dataclass(frozen=True)
class User:
    id: int
    username: str
    role: str
    is_active: bool
    password_hash: str = ""

    @property
    def role_enum(self) -> Role:
        return coerce_role(self.role)
