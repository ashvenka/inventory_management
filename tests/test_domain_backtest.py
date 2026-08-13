from __future__ import annotations

import pytest

from inventory_management.domain.backtest import (
    Metrics,
    aggregate_metrics,
    fold_metrics,
    rolling_origin_folds,
    sequences_available,
)
from inventory_management.errors import ValidationError

WINDOW = 12
HORIZON = 6
MIN_SEQUENCES = 12


def plan(total_rows: int, folds: int = 5):
    return rolling_origin_folds(total_rows, WINDOW, HORIZON, folds, MIN_SEQUENCES)


def test_folds_are_ordered_expanding_and_never_overlap():
    folds = plan(120)

    assert [fold.index for fold in folds] == [0, 1, 2, 3, 4]
    assert all(fold.sample_count == HORIZON for fold in folds)
    for earlier, later in zip(folds, folds[1:], strict=False):
        assert earlier.train_rows < later.train_rows
        assert earlier.test_end_row <= later.test_start_row


def test_no_fold_trains_on_data_from_its_own_test_window():
    for fold in plan(120):
        assert fold.train_rows == fold.test_start_row
        assert fold.test_end_row - fold.test_start_row == HORIZON


def test_the_last_fold_ends_on_the_final_observation():
    total_rows = 96
    folds = plan(total_rows)

    assert folds[-1].test_end_row == total_rows


def test_the_fold_plan_is_deterministic():
    assert plan(120) == plan(120)


def test_every_fold_meets_the_minimum_training_size():
    for fold in plan(120):
        assert sequences_available(fold.train_rows, WINDOW, HORIZON) >= MIN_SEQUENCES


def test_the_fold_count_shrinks_to_what_the_series_supports():
    folds = plan(40, folds=5)

    assert 1 <= len(folds) < 5
    assert sequences_available(folds[0].train_rows, WINDOW, HORIZON) >= MIN_SEQUENCES


def test_a_series_that_cannot_support_one_fold_is_rejected():
    with pytest.raises(ValidationError):
        plan(20)


def test_invalid_fold_requests_are_rejected():
    with pytest.raises(ValidationError):
        rolling_origin_folds(120, WINDOW, HORIZON, 0, MIN_SEQUENCES)
    with pytest.raises(ValidationError):
        rolling_origin_folds(120, WINDOW, 0, 3, MIN_SEQUENCES)


def test_metrics_are_computed_without_a_machine_learning_dependency():
    metrics = fold_metrics([10.0, 20.0], [12.0, 16.0])

    assert metrics.rmse == pytest.approx(3.1622776601683795)
    assert metrics.mae == pytest.approx(3.0)
    assert metrics.mape == pytest.approx(20.0)
    assert metrics.sample_count == 2


def test_a_perfect_forecast_scores_zero():
    metrics = fold_metrics([4.0, 5.0], [4.0, 5.0])

    assert metrics.rmse == 0.0
    assert metrics.mae == 0.0
    assert metrics.mape == 0.0


def test_mape_is_undefined_when_an_actual_value_is_zero():
    assert fold_metrics([0.0, 5.0], [1.0, 5.0]).mape is None


def test_mismatched_series_are_rejected():
    with pytest.raises(ValidationError):
        fold_metrics([1.0, 2.0], [1.0])


def test_the_aggregate_is_weighted_by_the_number_of_observations():
    aggregate = aggregate_metrics(
        [
            Metrics(rmse=2.0, mae=2.0, mape=10.0, sample_count=1),
            Metrics(rmse=4.0, mae=4.0, mape=20.0, sample_count=3),
        ]
    )

    assert aggregate.sample_count == 4
    assert aggregate.mae == pytest.approx(3.5)
    assert aggregate.mape == pytest.approx(17.5)
    assert aggregate.rmse == pytest.approx((((4.0 * 1) + (16.0 * 3)) / 4) ** 0.5)


def test_the_aggregate_drops_mape_when_any_fold_lacks_it():
    aggregate = aggregate_metrics(
        [
            Metrics(rmse=1.0, mae=1.0, mape=None, sample_count=2),
            Metrics(rmse=1.0, mae=1.0, mape=5.0, sample_count=2),
        ]
    )

    assert aggregate.mape is None


def test_aggregating_nothing_is_rejected():
    with pytest.raises(ValidationError):
        aggregate_metrics([])
