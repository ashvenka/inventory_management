from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from inventory_management.domain.forecasting import (
    FEATURES,
    TARGET,
    TRAIN_FRACTION,
    WINDOW_SIZE,
    create_multivariate_sequences,
    fit_scalers,
    future_dates,
    scale_frame,
    seasonal_features,
    training_row_count,
    training_split,
)
from inventory_management.errors import ValidationError


class RecordingScaler:
    def __init__(self) -> None:
        self.fitted_rows = None
        self.fitted_columns = None

    def fit(self, frame):
        self.fitted_rows = len(frame)
        self.fitted_columns = list(frame.columns)
        return self

    def transform(self, frame):
        return np.asarray(frame, dtype=float)


def monthly_series(periods: int = 60) -> pd.DataFrame:
    index = pd.date_range("2015-01-31", periods=periods, freq="ME")
    frame = pd.DataFrame({"Sales": np.arange(1, periods + 1, dtype=float)}, index=index)
    return seasonal_features(frame)


def test_seasonal_features_preserve_the_original_series():
    frame = monthly_series(24)

    assert frame["Sales_Original"].equals(frame["Sales"])
    assert frame["Month"].tolist() == [d.month for d in frame.index]
    assert frame["Quarter"].tolist() == [d.quarter for d in frame.index]


@pytest.mark.parametrize("horizon", [1, 6, 12, 36])
def test_training_row_count_matches_the_sequences_consumed_by_training(horizon):
    frame = monthly_series(120)
    total_sequences, split, train_rows = training_row_count(
        len(frame), WINDOW_SIZE, horizon, TRAIN_FRACTION
    )

    assert total_sequences == len(frame) - WINDOW_SIZE - horizon + 1
    assert split == int(TRAIN_FRACTION * total_sequences)
    if split:
        assert train_rows == split + WINDOW_SIZE + horizon - 1
        assert train_rows <= len(frame)


def test_insufficient_history_yields_no_trainable_split():
    split = training_split(12, WINDOW_SIZE, 6, TRAIN_FRACTION)

    assert split.total_sequences == 0
    assert split.split == 0
    assert not split.is_trainable


def test_scalers_are_fitted_only_on_the_training_window():
    frame = monthly_series(60)
    horizon = 6
    _, split, train_rows = training_row_count(len(frame), WINDOW_SIZE, horizon, TRAIN_FRACTION)

    sales_scaler, other_scaler = fit_scalers(frame, train_rows, RecordingScaler)

    assert sales_scaler.fitted_rows == train_rows
    assert sales_scaler.fitted_rows < len(frame)
    assert sales_scaler.fitted_columns == [TARGET]
    assert other_scaler.fitted_rows == train_rows


def test_the_last_training_sequence_ends_exactly_at_the_scaler_window():
    frame = monthly_series(60)
    horizon = 6
    _, split, train_rows = training_row_count(len(frame), WINDOW_SIZE, horizon, TRAIN_FRACTION)

    scaled = scale_frame(frame, *fit_scalers(frame, train_rows, RecordingScaler))
    X, y = create_multivariate_sequences(scaled, FEATURES, TARGET, WINDOW_SIZE, horizon)

    last_training_row = split - 1 + WINDOW_SIZE + horizon
    assert last_training_row == train_rows
    assert X.shape == (len(frame) - WINDOW_SIZE - horizon + 1, WINDOW_SIZE, len(FEATURES))
    assert y.shape[1] == horizon


def test_fitting_scalers_beyond_the_series_is_rejected():
    frame = monthly_series(20)
    with pytest.raises(ValidationError):
        fit_scalers(frame, 0, RecordingScaler)
    with pytest.raises(ValidationError):
        fit_scalers(frame, 21, RecordingScaler)


def test_future_dates_continue_the_month_end_series():
    frame = monthly_series(24)
    horizon = 3
    dates = future_dates(frame.index[-1], horizon)

    assert len(dates) == horizon
    assert (dates > frame.index[-1]).all()
    assert all(date == date + pd.offsets.MonthEnd(0) for date in dates)
