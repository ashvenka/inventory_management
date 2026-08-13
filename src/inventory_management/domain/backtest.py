from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError


@dataclass(frozen=True)
class Fold:
    """One rolling-origin evaluation window, expressed in row offsets of the series."""

    index: int
    train_rows: int
    test_start_row: int
    test_end_row: int

    @property
    def sample_count(self) -> int:
        return self.test_end_row - self.test_start_row


@dataclass(frozen=True)
class Metrics:
    rmse: float
    mae: float
    mape: float | None
    sample_count: int


def sequences_available(train_rows: int, window_size: int, horizon: int) -> int:
    """How many supervised training sequences a leading window of rows yields."""
    return max(train_rows - window_size - horizon + 1, 0)


def rolling_origin_folds(
    total_rows: int,
    window_size: int,
    horizon: int,
    folds: int,
    min_train_sequences: int,
) -> list[Fold]:
    """Expanding-window folds, oldest first, each scoring one full horizon.

    The number of folds is reduced when the series cannot support the requested count; a series
    that cannot support a single fold is rejected.
    """
    total_rows = int(total_rows)
    window_size = int(window_size)
    horizon = int(horizon)
    folds = int(folds)
    min_train_sequences = int(min_train_sequences)
    if window_size < 1:
        raise ValidationError("window_size must be at least 1 month.")
    if horizon < 1:
        raise ValidationError("forecast_horizon must be at least 1 month.")
    if folds < 1:
        raise ValidationError("At least one backtest fold is required.")
    if min_train_sequences < 1:
        raise ValidationError("min_train_sequences must be at least 1.")

    smallest_train_rows = min_train_sequences + window_size + horizon - 1
    capacity = (total_rows - smallest_train_rows) // horizon
    usable = min(folds, capacity)
    if usable < 1:
        raise ValidationError(
            "Not enough sales history to backtest this product: "
            f"{total_rows} observation(s) available, at least {smallest_train_rows + horizon} needed."
        )

    plan: list[Fold] = []
    for index in range(usable):
        test_end_row = total_rows - (usable - 1 - index) * horizon
        test_start_row = test_end_row - horizon
        plan.append(
            Fold(
                index=index,
                train_rows=test_start_row,
                test_start_row=test_start_row,
                test_end_row=test_end_row,
            )
        )
    return plan


def fold_metrics(actual: Sequence[float], predicted: Sequence[float]) -> Metrics:
    """RMSE / MAE / MAPE for one fold. MAPE is undefined when any actual value is zero."""
    actual_values = np.asarray(actual, dtype=float).ravel()
    predicted_values = np.asarray(predicted, dtype=float).ravel()
    if actual_values.size == 0:
        raise ValidationError("Metrics need at least one observation.")
    if actual_values.size != predicted_values.size:
        raise ValidationError("Actual and predicted series must have the same length.")

    error = actual_values - predicted_values
    rmse = float(np.sqrt(np.mean(np.square(error))))
    mae = float(np.mean(np.abs(error)))
    mape = None
    if np.all(actual_values != 0):
        mape = float(np.mean(np.abs(error / actual_values)) * 100.0)
    return Metrics(rmse=rmse, mae=mae, mape=mape, sample_count=int(actual_values.size))


def aggregate_metrics(per_fold: Sequence[Metrics]) -> Metrics:
    """Sample-weighted aggregate across folds."""
    if not per_fold:
        raise ValidationError("Aggregating metrics needs at least one fold.")
    weights = np.array([metrics.sample_count for metrics in per_fold], dtype=float)
    total = float(weights.sum())
    squared = np.array([metrics.rmse**2 for metrics in per_fold], dtype=float)
    absolute = np.array([metrics.mae for metrics in per_fold], dtype=float)
    rmse = float(np.sqrt(float((squared * weights).sum()) / total))
    mae = float((absolute * weights).sum() / total)
    mape = None
    if all(metrics.mape is not None for metrics in per_fold):
        percentages = np.array([float(metrics.mape) for metrics in per_fold], dtype=float)
        mape = float((percentages * weights).sum() / total)
    return Metrics(rmse=rmse, mae=mae, mape=mape, sample_count=int(total))
