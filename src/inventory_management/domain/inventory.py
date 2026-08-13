from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..errors import ValidationError

PRODUCT_COLUMNS = [
    "ProductID",
    "ProductName",
    "CategoryID",
    "ProductPrice",
    "ProductExpiry",
    "Quantity",
]


def with_derived_columns(products: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    frame = products.copy()
    frame["ExpiryDate"] = pd.to_datetime(frame["ProductExpiry"], errors="coerce")
    frame["TotalValue"] = frame["Quantity"] * frame["ProductPrice"]
    frame["IsExpired"] = frame["ExpiryDate"] < as_of
    return frame


def classify_expiry(
    products: pd.DataFrame, as_of: pd.Timestamp, threshold_days: int
) -> tuple[pd.Series, pd.Series]:
    if threshold_days < 0:
        raise ValidationError("threshold_days must not be negative.")
    expiry = products["ExpiryDate"]
    limit = as_of + pd.Timedelta(days=threshold_days)
    expired = expiry < as_of
    nearing = (expiry >= as_of) & (expiry <= limit)
    return expired, nearing


def low_stock_mask(products: pd.DataFrame, low_stock_threshold: int) -> pd.Series:
    return products["Quantity"] <= low_stock_threshold


@dataclass(frozen=True)
class ValuationSummary:
    sellable_value: float
    expired_value: float
    category_summary: pd.DataFrame

    @property
    def total_value(self) -> float:
        return self.sellable_value + self.expired_value


def valuation_split(products: pd.DataFrame, as_of: pd.Timestamp) -> ValuationSummary:
    frame = products if "IsExpired" in products.columns else with_derived_columns(products, as_of)
    sellable = frame[~frame["IsExpired"]]
    expired = frame[frame["IsExpired"]]
    category_summary = (
        sellable.groupby("CategoryName", dropna=False)
        .agg({"Quantity": "sum", "TotalValue": "sum"})
        .reset_index()
    )
    return ValuationSummary(
        sellable_value=float(sellable["TotalValue"].sum()),
        expired_value=float(expired["TotalValue"].sum()),
        category_summary=category_summary,
    )


@dataclass(frozen=True)
class StockChangePlan:
    delta: int
    unit_price: float
    total_value: float


def plan_sale(quantity: int, unit_price: float, quantity_before: int | None = None) -> StockChangePlan:
    quantity = int(quantity)
    unit_price = float(unit_price)
    if quantity < 1:
        raise ValidationError("Sale quantity must be at least 1 unit.")
    if unit_price < 0:
        raise ValidationError("Sale price must not be negative.")
    if quantity_before is not None and quantity > int(quantity_before):
        raise ValidationError(
            f"Only {int(quantity_before)} unit(s) in stock; cannot sell {quantity}."
        )
    return StockChangePlan(delta=-quantity, unit_price=unit_price, total_value=quantity * unit_price)


def plan_restock(quantity_to_add: int, unit_price: float) -> StockChangePlan:
    quantity_to_add = int(quantity_to_add)
    unit_price = float(unit_price)
    if quantity_to_add < 1:
        raise ValidationError("Restock quantity must be at least 1 unit.")
    if unit_price < 0:
        raise ValidationError("Unit price must not be negative.")
    return StockChangePlan(
        delta=quantity_to_add,
        unit_price=unit_price,
        total_value=quantity_to_add * unit_price,
    )


def plan_write_off(quantity_on_hand: int, unit_price: float) -> StockChangePlan:
    quantity_on_hand = int(quantity_on_hand)
    if quantity_on_hand < 1:
        raise ValidationError("Write-off requires at least 1 unit on hand.")
    unit_price = float(unit_price)
    return StockChangePlan(
        delta=-quantity_on_hand,
        unit_price=unit_price,
        total_value=quantity_on_hand * unit_price,
    )
