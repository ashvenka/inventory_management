from __future__ import annotations

import hashlib
import importlib.util
import os
import random
from pathlib import Path

import numpy as np

from ..errors import ForecastingUnavailable

DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 16
DEFAULT_VALIDATION_SPLIT = 0.1
LSTM_UNITS = 64
ARTIFACT_SUFFIX = ".keras"
CHUNK_BYTES = 1024 * 1024


def tensorflow_available() -> bool:
    """Probe for the optional deep-learning dependency without importing it."""
    return importlib.util.find_spec("tensorflow") is not None


def require_tensorflow() -> None:
    if not tensorflow_available():
        raise ForecastingUnavailable(
            "TensorFlow is not installed. Install the forecasting extra to train or load models."
        )


def set_random_seed(seed: int) -> None:
    """Seed every source of randomness the training path uses."""
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(int(seed))
    np.random.seed(int(seed))
    if tensorflow_available():
        import tensorflow as tf

        tf.keras.utils.set_random_seed(int(seed))


def build_model(
    window_size: int, feature_count: int, forecast_horizon: int, units: int = LSTM_UNITS
):
    require_tensorflow()
    from tensorflow.keras.layers import LSTM, Dense, Input
    from tensorflow.keras.models import Sequential

    model = Sequential()
    model.add(Input(shape=(window_size, feature_count)))
    model.add(LSTM(units))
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
    units: int = LSTM_UNITS,
    validation_split: float = DEFAULT_VALIDATION_SPLIT,
    seed: int | None = None,
):
    if seed is not None:
        set_random_seed(seed)
    model = build_model(window_size, X_train.shape[2], forecast_horizon, units)
    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        shuffle=False,
        verbose=0,
    )
    return model


def save_artifact(model, path: Path | str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination)
    return destination


def load_artifact(path: Path | str):
    require_tensorflow()
    from tensorflow.keras.models import load_model

    source = Path(path)
    if not source.exists():
        raise ForecastingUnavailable(f"The model artefact {source} is missing from disk.")
    return load_model(source)


def sha256_of(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()
