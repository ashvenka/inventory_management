from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inventory_management.config import load_forecast_settings
from inventory_management.db.models import Estimator
from inventory_management.errors import ModelNotTrained
from inventory_management.services.forecasting import (
    current_model_for,
    evaluations_for,
    forecast_with_intervals,
    train_and_register,
)

pytestmark = pytest.mark.slow

CATEGORY = "Dairy"
PRODUCT = "Whole Milk"


def sales_frame(periods: int = 48) -> pd.DataFrame:
    index = pd.date_range("2015-01-31", periods=periods, freq="ME")
    seasonal = 100 + 20 * np.sin(np.arange(periods) * np.pi / 6) + np.arange(periods)
    return pd.DataFrame(
        {"Category": CATEGORY, "ProductName": PRODUCT, "Sales": seasonal.astype(float)},
        index=index,
    )


def fast_settings(tmp_path: Path):
    return load_forecast_settings(
        {
            "INVENTORY_FORECAST_EPOCHS": "1",
            "INVENTORY_FORECAST_BATCH_SIZE": "8",
            "INVENTORY_FORECAST_WINDOW_SIZE": "6",
            "INVENTORY_FORECAST_HORIZON": "3",
            "INVENTORY_FORECAST_LSTM_UNITS": "4",
            "INVENTORY_FORECAST_BACKTEST_FOLDS": "2",
            "INVENTORY_FORECAST_MIN_TRAIN_SEQUENCES": "6",
            "INVENTORY_FORECAST_ARTIFACT_DIR": str(tmp_path / "models"),
        },
        tmp_path,
    )


def test_training_registers_a_version_with_a_loadable_artifact(database, analyst, tmp_path):
    pytest.importorskip("tensorflow")
    settings = fast_settings(tmp_path)

    assert current_model_for(database, CATEGORY, PRODUCT) is None

    report = train_and_register(
        database, analyst, CATEGORY, PRODUCT, settings=settings, sales=sales_frame()
    )

    record = current_model_for(database, CATEGORY, PRODUCT)
    assert record is not None
    assert record.version == 1
    assert record.actor_username == analyst.username
    assert Path(record.artifact_path).exists()
    assert Path(record.artifact_path).is_relative_to(tmp_path)
    assert report.fold_count == 2


def test_every_estimator_is_scored_on_the_same_folds(database, analyst, tmp_path):
    pytest.importorskip("tensorflow")

    report = train_and_register(
        database,
        analyst,
        CATEGORY,
        PRODUCT,
        settings=fast_settings(tmp_path),
        sales=sales_frame(),
    )

    stored = evaluations_for(database, report.model.id)
    aggregates = {evaluation.estimator for evaluation in stored if evaluation.is_aggregate}
    per_fold = [evaluation for evaluation in stored if not evaluation.is_aggregate]

    assert aggregates == {
        Estimator.CANDIDATE,
        Estimator.NAIVE,
        Estimator.SEASONAL_NAIVE,
        Estimator.MOVING_AVERAGE,
    }
    assert len(per_fold) == 8
    assert {evaluation.fold_index for evaluation in per_fold} == {0, 1}


def test_the_forecast_carries_a_bracketing_interval_for_every_step(database, analyst, tmp_path):
    pytest.importorskip("tensorflow")
    sales = sales_frame()

    train_and_register(
        database, analyst, CATEGORY, PRODUCT, settings=fast_settings(tmp_path), sales=sales
    )
    frame, record = forecast_with_intervals(database, analyst, CATEGORY, PRODUCT, sales)

    assert list(frame.columns) == ["Date", "Predicted Sales", "Lower Bound", "Upper Bound"]
    assert len(frame) == record.horizon
    assert (frame["Lower Bound"] <= frame["Predicted Sales"]).all()
    assert (frame["Predicted Sales"] <= frame["Upper Bound"]).all()
    assert (frame["Lower Bound"] >= 0).all()
    assert (frame["Date"] > sales.index.max()).all()


def test_forecasting_before_any_training_run_is_refused(database, analyst):
    with pytest.raises(ModelNotTrained):
        forecast_with_intervals(database, analyst, CATEGORY, PRODUCT, sales_frame())
