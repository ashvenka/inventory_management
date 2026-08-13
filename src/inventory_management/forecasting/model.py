from __future__ import annotations

import numpy as np

DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 16
DEFAULT_VALIDATION_SPLIT = 0.1
LSTM_UNITS = 64


def build_model(window_size: int, feature_count: int, forecast_horizon: int):
    from tensorflow.keras.layers import LSTM, Dense, Input
    from tensorflow.keras.models import Sequential

    model = Sequential()
    model.add(Input(shape=(window_size, feature_count)))
    model.add(LSTM(LSTM_UNITS))
    model.add(Dense(forecast_horizon))
    model.compile(optimizer="adam", loss="mse")
    return model


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    window_size: int,
    forecast_horizon: int,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
):
    model = build_model(window_size, X_train.shape[2], forecast_horizon)
    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=DEFAULT_VALIDATION_SPLIT,
        verbose=0,
    )
    return model
