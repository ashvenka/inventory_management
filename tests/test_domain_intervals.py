from __future__ import annotations

import pytest

from inventory_management.domain.intervals import apply_intervals, residual_quantiles
from inventory_management.errors import ValidationError

RESIDUALS = [[-10.0, -5.0, 0.0, 5.0, 10.0], [-2.0, -1.0, 0.0, 1.0, 2.0]]


def test_one_offset_pair_is_produced_per_horizon_step():
    quantiles = residual_quantiles(RESIDUALS, 0.1, 0.9)

    assert len(quantiles) == 2
    assert all(lower <= 0.0 <= upper for lower, upper in quantiles)


def test_a_wider_residual_spread_produces_a_wider_band():
    (wide_low, wide_high), (narrow_low, narrow_high) = residual_quantiles(RESIDUALS, 0.1, 0.9)

    assert wide_high - wide_low > narrow_high - narrow_low


def test_a_step_without_residuals_degrades_to_a_point_forecast():
    quantiles = residual_quantiles([[]], 0.05, 0.95)

    lower, point, upper = apply_intervals([50.0], quantiles)

    assert quantiles == [(0.0, 0.0)]
    assert lower.tolist() == point.tolist() == upper.tolist() == [50.0]


def test_the_band_always_brackets_the_point_forecast():
    quantiles = residual_quantiles(RESIDUALS, 0.05, 0.95)

    lower, point, upper = apply_intervals([100.0, 80.0], quantiles)

    assert all(lower <= point) and all(point <= upper)


def test_the_lower_bound_never_goes_below_zero():
    lower, point, upper = apply_intervals([3.0], [(-50.0, 20.0)])

    assert lower.tolist() == [0.0]
    assert point.tolist() == [3.0]
    assert upper.tolist() == [23.0]


def test_a_negative_point_forecast_is_clamped_to_zero():
    lower, point, upper = apply_intervals([-5.0], [(-1.0, 4.0)])

    assert lower.tolist() == [0.0]
    assert point.tolist() == [0.0]
    assert upper.tolist() == [4.0]


def test_intervals_are_deterministic_for_the_same_residuals():
    assert residual_quantiles(RESIDUALS, 0.05, 0.95) == residual_quantiles(RESIDUALS, 0.05, 0.95)


def test_invalid_quantiles_and_mismatched_horizons_are_rejected():
    with pytest.raises(ValidationError):
        residual_quantiles(RESIDUALS, 0.9, 0.1)
    with pytest.raises(ValidationError):
        residual_quantiles([], 0.05, 0.95)
    with pytest.raises(ValidationError):
        apply_intervals([1.0, 2.0], [(0.0, 1.0)])
