from __future__ import annotations

import pandas as pd
import pytest

from inventory_management.domain.inventory import (
    classify_expiry,
    low_stock_mask,
    plan_restock,
    plan_sale,
    plan_write_off,
    valuation_split,
    with_derived_columns,
)
from inventory_management.errors import ValidationError

AS_OF = pd.Timestamp("2026-06-15")


def sample_products() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ProductID": "P1", "ProductName": "Widget", "CategoryName": "Electronics",
             "ProductPrice": 10.0, "ProductExpiry": "2027-01-01", "Quantity": 5},
            {"ProductID": "P2", "ProductName": "Gadget", "CategoryName": "Electronics",
             "ProductPrice": 20.0, "ProductExpiry": "2026-06-20", "Quantity": 3},
            {"ProductID": "P3", "ProductName": "Yogurt", "CategoryName": "Groceries",
             "ProductPrice": 4.0, "ProductExpiry": "2026-06-01", "Quantity": 7},
            {"ProductID": "P4", "ProductName": "Pen", "CategoryName": "Stationaries",
             "ProductPrice": 1.5, "ProductExpiry": None, "Quantity": 100},
        ]
    )


def test_expiry_buckets_are_disjoint_and_bounded_by_the_threshold():
    frame = with_derived_columns(sample_products(), AS_OF)
    expired, nearing = classify_expiry(frame, AS_OF, 30)

    assert not (expired & nearing).any()
    assert frame.loc[expired, "ProductID"].tolist() == ["P3"]
    assert frame.loc[nearing, "ProductID"].tolist() == ["P2"]
    assert (frame.loc[nearing, "ExpiryDate"] <= AS_OF + pd.Timedelta(days=30)).all()


def test_products_expiring_today_are_not_expired():
    frame = with_derived_columns(sample_products(), AS_OF)
    frame.loc[0, "ExpiryDate"] = AS_OF
    expired, nearing = classify_expiry(frame, AS_OF, 30)

    assert not bool(expired.iloc[0])
    assert bool(nearing.iloc[0])


def test_missing_expiry_dates_are_never_flagged():
    frame = with_derived_columns(sample_products(), AS_OF)
    expired, nearing = classify_expiry(frame, AS_OF, 365)

    assert not bool(expired.iloc[3])
    assert not bool(nearing.iloc[3])
    assert not bool(frame.loc[3, "IsExpired"])


def test_negative_threshold_is_rejected():
    frame = with_derived_columns(sample_products(), AS_OF)
    with pytest.raises(ValidationError):
        classify_expiry(frame, AS_OF, -1)


def test_valuation_separates_sellable_from_expired_value():
    summary = valuation_split(sample_products(), AS_OF)

    assert summary.sellable_value == pytest.approx(10.0 * 5 + 20.0 * 3 + 1.5 * 100)
    assert summary.expired_value == pytest.approx(4.0 * 7)
    assert summary.total_value == pytest.approx(summary.sellable_value + summary.expired_value)


def test_category_rollup_excludes_expired_stock():
    summary = valuation_split(sample_products(), AS_OF)
    rollup = summary.category_summary.set_index("CategoryName")

    assert rollup.loc["Electronics", "Quantity"] == 8
    assert rollup.loc["Electronics", "TotalValue"] == pytest.approx(110.0)
    assert "Groceries" not in rollup.index
    assert rollup["TotalValue"].sum() == pytest.approx(summary.sellable_value)


def test_low_stock_mask_is_inclusive_of_the_threshold():
    frame = with_derived_columns(sample_products(), AS_OF)
    mask = low_stock_mask(frame, 5)

    assert frame.loc[mask, "ProductID"].tolist() == ["P1", "P2"]


def test_sale_plan_produces_a_negative_delta_and_total_value():
    plan = plan_sale(3, 12.5)

    assert plan.delta == -3
    assert plan.total_value == pytest.approx(37.5)


def test_sale_plan_rejects_non_positive_quantities_and_overselling():
    with pytest.raises(ValidationError):
        plan_sale(0, 10.0)
    with pytest.raises(ValidationError):
        plan_sale(5, 10.0, quantity_before=4)
    with pytest.raises(ValidationError):
        plan_sale(1, -1.0)


def test_restock_plan_adds_stock_and_rejects_non_positive_quantities():
    plan = plan_restock(10, 2.0)

    assert plan.delta == 10
    assert plan.total_value == pytest.approx(20.0)
    with pytest.raises(ValidationError):
        plan_restock(0, 2.0)


def test_write_off_plan_removes_everything_on_hand():
    plan = plan_write_off(7, 4.0)

    assert plan.delta == -7
    assert plan.total_value == pytest.approx(28.0)
    with pytest.raises(ValidationError):
        plan_write_off(0, 4.0)
