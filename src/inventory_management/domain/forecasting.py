from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..errors import ValidationError

WINDOW_SIZE = 12
TRAIN_FRACTION = 0.8
FEATURES = ["Sales", "Month", "Quarter"]
TARGET = "Sales"
OTHER_FEATURES = ["Month", "Quarter"]


def seasonal_features(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    enriched["Month"] = enriched.index.month
    enriched["Quarter"] = enriched.index.quarter
    enriched["Year"] = enriched.index.year
    enriched["Sales_Original"] = enriched["Sales"]
    return enriched


def create_multivariate_sequences(
    data: pd.DataFrame,
    features: Sequence[str],
    target: str,
    window_size: int,
    forecast_horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(len(data) - window_size - forecast_horizon + 1):
        X.append(data[list(features)].iloc[i : i + window_size].values)
        y.append(data[target].iloc[i + window_size : i + window_size + forecast_horizon].values)
    return np.array(X), np.array(y)


def training_row_count(
    total_rows: int, window_size: int, forecast_horizon: int, train_fraction: float
) -> tuple[int, int, int]:
    total_sequences = max(total_rows - window_size - forecast_horizon + 1, 0)
    split = int(train_fraction * total_sequences)
    if split == 0:
        return total_sequences, 0, 0
    return total_sequences, split, split + window_size + forecast_horizon - 1


@dataclass(frozen=True)
class TrainingSplit:
    total_sequences: int
    split: int
    train_rows: int

    @property
    def is_trainable(self) -> bool:
        return self.split > 0 and self.split < self.total_sequences


def training_split(
    total_rows: int,
    window_size: int = WINDOW_SIZE,
    forecast_horizon: int = 1,
    train_fraction: float = TRAIN_FRACTION,
) -> TrainingSplit:
    total_sequences, split, train_rows = training_row_count(
        total_rows, window_size, forecast_horizon, train_fraction
    )
    return TrainingSplit(total_sequences=total_sequences, split=split, train_rows=train_rows)


def fit_scalers(frame: pd.DataFrame, train_rows: int, scaler_factory: Callable[[], object]):
    if train_rows < 1:
        raise ValidationError("Scalers must be fitted on at least one row of training data.")
    if train_rows > len(frame):
        raise ValidationError("Scalers cannot be fitted on more rows than the series contains.")
    training_window = frame.iloc[:train_rows]
    sales_scaler = scaler_factory().fit(training_window[[TARGET]])
    other_scaler = scaler_factory().fit(training_window[OTHER_FEATURES])
    return sales_scaler, other_scaler


def scale_frame(frame: pd.DataFrame, sales_scaler, other_scaler) -> pd.DataFrame:
    scaled = frame.copy()
    scaled[TARGET] = sales_scaler.transform(frame[[TARGET]])
    scaled[OTHER_FEATURES] = other_scaler.transform(frame[OTHER_FEATURES])
    return scaled


def future_dates(last_observed: pd.Timestamp, forecast_horizon: int) -> pd.DatetimeIndex:
    if forecast_horizon < 1:
        raise ValidationError("forecast_horizon must be at least 1 month.")
    return pd.date_range(start=last_observed, periods=forecast_horizon + 1, freq="ME")[1:]
