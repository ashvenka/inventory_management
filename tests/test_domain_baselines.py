from __future__ import annotations

import numpy as np
import pytest

from inventory_management.domain.baselines import (
    BASELINES,
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
)
from inventory_management.errors import ValidationError

SEASON = [float(value) for value in range(1, 13)]


def test_the_registry_exposes_three_orthogonal_baselines():
    assert set(BASELINES) == {"naive", "seasonal_naive", "moving_average"}


def test_naive_repeats_the_last_observation():
    forecast = naive_forecast([3.0, 7.0, 11.0], 4)

    assert forecast.tolist() == [11.0, 11.0, 11.0, 11.0]


def test_seasonal_naive_replays_the_previous_season_in_order():
    forecast = seasonal_naive_forecast(SEASON, 3, season_length=12)

    assert forecast.tolist() == [1.0, 2.0, 3.0]


def test_seasonal_naive_wraps_around_when_the_horizon_exceeds_the_season():
    forecast = seasonal_naive_forecast(SEASON, 14, season_length=12)

    assert forecast[12] == 1.0
    assert forecast[13] == 2.0


def test_seasonal_naive_falls_back_to_naive_below_one_full_season():
    short = [4.0, 9.0]

    assert seasonal_naive_forecast(short, 3, season_length=12).tolist() == [9.0, 9.0, 9.0]


def test_moving_average_holds_the_trailing_mean_flat():
    forecast = moving_average_forecast([2.0, 4.0, 6.0, 8.0], 2, window=3)

    assert forecast.tolist() == [6.0, 6.0]


def test_moving_average_shrinks_the_window_to_the_available_history():
    forecast = moving_average_forecast([5.0, 15.0], 1, window=12)

    assert forecast.tolist() == [10.0]


def test_every_baseline_returns_exactly_one_value_per_horizon_step():
    for forecaster in BASELINES.values():
        forecast = forecaster(SEASON, 7)
        assert np.asarray(forecast).shape == (7,)


def test_empty_history_and_non_positive_horizons_are_rejected():
    for forecaster in BASELINES.values():
        with pytest.raises(ValidationError):
            forecaster([], 3)
        with pytest.raises(ValidationError):
            forecaster(SEASON, 0)
