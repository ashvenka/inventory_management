from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..errors import ValidationError

DEFAULT_LOWER_QUANTILE = 0.05
DEFAULT_UPPER_QUANTILE = 0.95


def residual_quantiles(
    residuals_by_step: Sequence[Sequence[float]],
    lower: float = DEFAULT_LOWER_QUANTILE,
    upper: float = DEFAULT_UPPER_QUANTILE,
) -> list[tuple[float, float]]:
    """Per-horizon-step (lower, upper) offsets taken from backtest residuals.

    Residuals are ``actual - predicted``. A step with no observed residual contributes a zero-width
    offset, which degrades to a point forecast rather than an invented band.
    """
    if not 0.0 <= lower < upper <= 1.0:
        raise ValidationError("Interval quantiles must satisfy 0 <= lower < upper <= 1.")
    if len(residuals_by_step) == 0:
        raise ValidationError("Interval construction needs at least one horizon step.")

    offsets: list[tuple[float, float]] = []
    for step_residuals in residuals_by_step:
        values = np.asarray(step_residuals, dtype=float).ravel()
        if values.size == 0:
            offsets.append((0.0, 0.0))
            continue
        low = float(np.quantile(values, lower))
        high = float(np.quantile(values, upper))
        offsets.append((min(low, 0.0), max(high, 0.0)))
    return offsets


def apply_intervals(
    point_forecast: Sequence[float], quantiles: Sequence[Sequence[float]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn a point forecast into (lower, point, upper), clamped at zero and always ordered."""
    point = np.asarray(point_forecast, dtype=float).ravel()
    if point.size == 0:
        raise ValidationError("A forecast must contain at least one horizon step.")
    if len(quantiles) != point.size:
        raise ValidationError("One interval offset per horizon step is required.")

    point = np.maximum(point, 0.0)
    offsets = np.asarray([[float(pair[0]), float(pair[1])] for pair in quantiles], dtype=float)
    lower = np.maximum(point + offsets[:, 0], 0.0)
    upper = point + offsets[:, 1]
    lower = np.minimum(lower, point)
    upper = np.maximum(upper, point)
    return lower, point, upper
