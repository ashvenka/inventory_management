from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from inventory_management.db.models import Estimator, ModelStatus
from inventory_management.db.repositories import (
    ForecastEvaluationRepository,
    ForecastModelRepository,
)
from inventory_management.domain.backtest import rolling_origin_folds
from inventory_management.domain.forecasting import (
    FEATURES,
    ScalerParams,
    fit_scaler_params,
    invert_scaling,
    scale_with_params,
    seasonal_features,
)
from inventory_management.errors import ValidationError
from inventory_management.forecasting.registry import artifact_path_for, slugify
from inventory_management.services.forecasting import (
    best_estimator,
    comparison_frame,
    current_model_for,
    evaluations_for,
    provenance_for,
    series_for,
)

CATEGORY = "Dairy"
PRODUCT = "Whole Milk"


def monthly_frame(periods: int = 60) -> pd.DataFrame:
    index = pd.date_range("2015-01-31", periods=periods, freq="ME")
    return pd.DataFrame({"Sales": np.arange(1, periods + 1, dtype=float)}, index=index)


def sales_frame(periods: int = 60) -> pd.DataFrame:
    frame = monthly_frame(periods)
    return frame.assign(Category=CATEGORY, ProductName=PRODUCT)


def register(database, actor, **overrides):
    payload = {
        "category": CATEGORY,
        "product_name": PRODUCT,
        "horizon": 6,
        "window_size": 12,
        "feature_set": FEATURES,
        "train_start": "2015-01-31",
        "train_end": "2019-12-31",
        "observation_count": 60,
        "scaler_params": {"columns": list(FEATURES), "scale": [0.5, 1.0, 1.0], "offset": [0.0, 0.0, 0.0]},
        "hyperparameters": {"epochs": 3, "backtest_folds": 5, "min_train_sequences": 12},
        "interval_residuals": [(-2.0, 3.0)] * 6,
        "artifact_path": "/tmp/v1.keras",
        "artifact_sha256": "0" * 64,
        "code_version": "2.0.0+test",
        "actor_user_id": actor.id,
        "actor_username": actor.username,
    }
    payload.update(overrides)
    with database.transaction() as connection:
        return ForecastModelRepository(connection).register(**payload)


def test_the_registry_tables_are_created_by_a_migration(database):
    with database.connection() as connection:
        tables = {
            row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }

    assert {"forecast_models", "forecast_evaluations"}.issubset(tables)


def test_registering_a_version_supersedes_the_previous_one(database, analyst):
    first = register(database, analyst)
    second = register(database, analyst)

    with database.connection() as connection:
        repository = ForecastModelRepository(connection)
        history = repository.history_for(CATEGORY, PRODUCT)
        current = repository.current_for(CATEGORY, PRODUCT)

    assert (first.version, second.version) == (1, 2)
    assert current.id == second.id
    assert [record.status for record in history] == [ModelStatus.SUPERSEDED, ModelStatus.CURRENT]


def test_versions_are_numbered_per_series(database, analyst):
    register(database, analyst)
    other = register(database, analyst, product_name="Skimmed Milk")

    assert other.version == 1


def test_a_version_without_an_acting_user_is_refused(database, analyst):
    with pytest.raises(ValidationError):
        register(database, analyst, actor_username="")


def test_no_current_model_exists_before_the_first_training_run(database):
    assert current_model_for(database, CATEGORY, PRODUCT) is None


def test_evaluations_round_trip_for_the_candidate_and_every_baseline(database, analyst):
    record = register(database, analyst)
    rows = []
    for estimator in (
        Estimator.CANDIDATE,
        Estimator.NAIVE,
        Estimator.SEASONAL_NAIVE,
        Estimator.MOVING_AVERAGE,
    ):
        rows.append(
            {
                "estimator": estimator,
                "fold_index": 0,
                "train_end": "2019-06-30",
                "test_start": "2019-07-31",
                "test_end": "2019-12-31",
                "rmse": 5.0,
                "mae": 4.0,
                "mape": 2.0,
                "sample_count": 6,
            }
        )
        rows.append(
            {
                "estimator": estimator,
                "fold_index": None,
                "rmse": 1.0 if estimator == Estimator.CANDIDATE else 9.0,
                "mae": 1.0,
                "mape": None,
                "sample_count": 30,
            }
        )
    with database.transaction() as connection:
        ForecastEvaluationRepository(connection).record_many(record.id, rows)

    stored = evaluations_for(database, record.id)
    aggregates = [evaluation for evaluation in stored if evaluation.is_aggregate]

    assert len(stored) == 8
    assert len(aggregates) == 4
    assert best_estimator(stored) == Estimator.CANDIDATE
    assert list(comparison_frame(stored)["Estimator"])[0] == Estimator.CANDIDATE


def test_the_stored_metadata_alone_reproduces_the_fold_plan(database, analyst):
    record = register(database, analyst)

    folds = rolling_origin_folds(
        record.observation_count,
        record.window_size,
        record.horizon,
        record.hyperparameters["backtest_folds"],
        record.hyperparameters["min_train_sequences"],
    )

    assert [fold.index for fold in folds] == [0, 1, 2, 3, 4]
    assert folds[-1].test_end_row == record.observation_count


def test_the_stored_scaler_reproduces_training_time_scaling_without_scikit_learn(database, analyst):
    enriched = seasonal_features(monthly_frame(60))
    params = fit_scaler_params(enriched, FEATURES, 48)
    record = register(database, analyst, scaler_params=params.to_dict())

    restored = ScalerParams.from_dict(record.scaler_params)
    scaled = scale_with_params(enriched, restored)

    assert restored == params
    assert scaled["Sales"].iloc[0] == pytest.approx(0.0)
    assert list(invert_scaling(scaled["Sales"].to_numpy(), restored)) == pytest.approx(
        list(enriched["Sales"])
    )


def test_a_model_is_flagged_stale_when_newer_sales_exist(database, analyst):
    register(database, analyst, train_end="2019-12-31")
    sales = sales_frame(60)

    provenance = provenance_for(database, CATEGORY, PRODUCT, sales)

    assert provenance.latest_observation == "2019-12-31"
    assert not provenance.is_stale

    register(database, analyst, train_end="2018-12-31")
    assert provenance_for(database, CATEGORY, PRODUCT, sales).is_stale


def test_artifact_paths_are_stable_and_scoped_per_series_and_version(tmp_path):
    from inventory_management.config import load_forecast_settings

    settings = load_forecast_settings({"INVENTORY_FORECAST_ARTIFACT_DIR": str(tmp_path)}, tmp_path)

    first = artifact_path_for(settings, CATEGORY, PRODUCT, 1)
    second = artifact_path_for(settings, CATEGORY, PRODUCT, 2)

    assert first.parent == second.parent
    assert first.parent == tmp_path / slugify(CATEGORY) / slugify(PRODUCT)
    assert first.name == "v1.keras"
    assert second.name == "v2.keras"


def test_selecting_a_series_without_history_is_rejected():
    with pytest.raises(ValidationError):
        series_for(sales_frame(24), CATEGORY, "Unknown Product")
