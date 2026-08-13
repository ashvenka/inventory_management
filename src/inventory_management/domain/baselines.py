from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..errors import ValidationError

SEASON_LENGTH = 12
MOVING_AVERAGE_WINDOW = 3


def _history(series: Sequence[float]) -> np.ndarray:
    values = np.asarray(series, dtype=float).ravel()
    if values.size == 0:
        raise ValidationError("A baseline forecast needs at least one observation.")
    return values


def _validate_horizon(horizon: int) -> int:
    horizon = int(horizon)
    if horizon < 1:
        raise ValidationError("forecast_horizon must be at least 1 month.")
    return horizon


def naive_forecast(series: Sequence[float], horizon: int) -> np.ndarray:
    """Repeat the last observed value across the horizon."""
    values = _history(series)
    return np.repeat(values[-1], _validate_horizon(horizon))


def seasonal_naive_forecast(
    series: Sequence[float], horizon: int, season_length: int = SEASON_LENGTH
) -> np.ndarray:
    """Repeat the same month of the previous season.

    Falls back to the naive forecast when the series is shorter than one full season.
    """
    values = _history(series)
    horizon = _validate_horizon(horizon)
    season_length = int(season_length)
    if season_length < 1:
        raise ValidationError("season_length must be at least 1 month.")
    if values.size < season_length:
        return naive_forecast(values, horizon)
    season = values[-season_length:]
    return np.array([season[step % season_length] for step in range(horizon)], dtype=float)


def moving_average_forecast(
    series: Sequence[float], horizon: int, window: int = MOVING_AVERAGE_WINDOW
) -> np.ndarray:
    """Hold the trailing mean flat across the horizon."""
    values = _history(series)
    horizon = _validate_horizon(horizon)
    window = int(window)
    if window < 1:
        raise ValidationError("The moving-average window must cover at least one month.")
    effective = min(window, values.size)
    return np.repeat(float(values[-effective:].mean()), horizon)


BASELINES: dict[str, Callable[[Sequence[float], int], np.ndarray]] = {
    "naive": naive_forecast,
    "seasonal_naive": seasonal_naive_forecast,
    "moving_average": moving_average_forecast,
}
