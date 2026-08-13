from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import ForecastSettings
from ..db.engine import Database
from ..db.models import Estimator, ForecastModel, User
from ..db.repositories import ForecastEvaluationRepository, ForecastModelRepository
from ..domain.backtest import (
    Fold,
    Metrics,
    aggregate_metrics,
    fold_metrics,
    rolling_origin_folds,
    sequences_available,
)
from ..domain.baselines import BASELINES
from ..domain.forecasting import (
    FEATURES,
    TARGET,
    ScalerParams,
    create_multivariate_sequences,
    fit_scaler_params,
    invert_scaling,
    scale_with_params,
    seasonal_features,
)
from ..domain.intervals import residual_quantiles
from ..errors import ValidationError
from .model import save_artifact, set_random_seed, sha256_of, train_model
from .registry import artifact_path_for, code_version


@dataclass(frozen=True)
class EstimatorScore:
    estimator: str
    fold_index: int | None
    train_end: str | None
    test_start: str | None
    test_end: str | None
    metrics: Metrics

    def as_row(self) -> dict:
        return {
            "estimator": self.estimator,
            "fold_index": self.fold_index,
            "train_end": self.train_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "rmse": self.metrics.rmse,
            "mae": self.metrics.mae,
            "mape": self.metrics.mape,
            "sample_count": self.metrics.sample_count,
        }


@dataclass(frozen=True)
class TrainingReport:
    model: ForecastModel
    fold_count: int
    scores: tuple[EstimatorScore, ...]

    def aggregate(self, estimator: str) -> Metrics | None:
        for score in self.scores:
            if score.estimator == estimator and score.fold_index is None:
                return score.metrics
        return None

    @property
    def summary(self) -> str:
        candidate = self.aggregate(Estimator.CANDIDATE)
        baselines = [
            (name, self.aggregate(name))
            for name in BASELINES
            if self.aggregate(name) is not None
        ]
        best = min(baselines, key=lambda item: item[1].rmse) if baselines else None
        parts = [
            f"{self.model.category}/{self.model.product_name}",
            f"v{self.model.version}",
            f"folds={self.fold_count}",
        ]
        if candidate is not None:
            parts.append(f"rmse={candidate.rmse:.2f}")
        if best is not None:
            parts.append(f"best_baseline={best[0]}:{best[1].rmse:.2f}")
        return "  ".join(parts)


def _iso(value: pd.Timestamp) -> str:
    return pd.Timestamp(value).date().isoformat()


def prepare_series(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and enrich the monthly series a product is trained on."""
    if TARGET not in frame.columns:
        raise ValidationError("The training series must carry a Sales column.")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValidationError("The training series must be indexed by observation date.")
    ordered = frame.sort_index()
    if ordered.empty:
        raise ValidationError("The training series is empty.")
    return seasonal_features(ordered)


def _input_window(scaled: pd.DataFrame, window_size: int, end_row: int) -> np.ndarray:
    start = end_row - window_size
    if start < 0:
        raise ValidationError("The input window reaches before the start of the series.")
    return np.array([scaled[FEATURES].iloc[start:end_row].to_numpy(dtype=float)])


def _fit_fold_model(
    enriched: pd.DataFrame,
    train_rows: int,
    window_size: int,
    horizon: int,
    settings: ForecastSettings,
) -> tuple[object, ScalerParams, pd.DataFrame]:
    params = fit_scaler_params(enriched, FEATURES, train_rows)
    scaled = scale_with_params(enriched, params)
    X, y = create_multivariate_sequences(scaled, FEATURES, TARGET, window_size, horizon)
    usable = sequences_available(train_rows, window_size, horizon)
    if usable < 1:
        raise ValidationError("The training window is too short to build a single sequence.")
    model = train_model(
        X[:usable],
        y[:usable],
        window_size,
        horizon,
        epochs=settings.epochs,
        batch_size=settings.batch_size,
        units=settings.lstm_units,
        validation_split=settings.validation_split,
    )
    return model, params, scaled


def _predict(model, scaled: pd.DataFrame, params: ScalerParams, window_size: int, end_row: int):
    scaled_prediction = model.predict(_input_window(scaled, window_size, end_row), verbose=0)
    return invert_scaling(np.asarray(scaled_prediction)[0], params)


def _baseline_scores(
    enriched: pd.DataFrame, fold: Fold, horizon: int, actual: np.ndarray
) -> dict[str, Metrics]:
    history = enriched[TARGET].iloc[: fold.train_rows].to_numpy(dtype=float)
    return {
        name: fold_metrics(actual, forecaster(history, horizon))
        for name, forecaster in BASELINES.items()
    }


def backtest(
    enriched: pd.DataFrame,
    folds: Sequence[Fold],
    horizon: int,
    settings: ForecastSettings,
) -> tuple[list[EstimatorScore], list[list[float]]]:
    """Train and score the candidate and every baseline on identical folds."""
    window_size = settings.window_size
    per_estimator: dict[str, list[Metrics]] = {Estimator.CANDIDATE: []}
    per_estimator.update({name: [] for name in BASELINES})
    residuals_by_step: list[list[float]] = [[] for _ in range(horizon)]
    scores: list[EstimatorScore] = []

    for fold in folds:
        model, params, scaled = _fit_fold_model(
            enriched, fold.train_rows, window_size, horizon, settings
        )
        predicted = _predict(model, scaled, params, window_size, fold.train_rows)
        actual = enriched[TARGET].iloc[fold.test_start_row : fold.test_end_row].to_numpy(dtype=float)
        window_dates = {
            "train_end": _iso(enriched.index[fold.train_rows - 1]),
            "test_start": _iso(enriched.index[fold.test_start_row]),
            "test_end": _iso(enriched.index[fold.test_end_row - 1]),
        }

        candidate = fold_metrics(actual, predicted)
        per_estimator[Estimator.CANDIDATE].append(candidate)
        scores.append(
            EstimatorScore(
                estimator=Estimator.CANDIDATE, fold_index=fold.index, metrics=candidate, **window_dates
            )
        )
        for step, residual in enumerate(actual - predicted):
            residuals_by_step[step].append(float(residual))

        for name, metrics in _baseline_scores(enriched, fold, horizon, actual).items():
            per_estimator[name].append(metrics)
            scores.append(
                EstimatorScore(estimator=name, fold_index=fold.index, metrics=metrics, **window_dates)
            )

    for estimator, per_fold in per_estimator.items():
        scores.append(
            EstimatorScore(
                estimator=estimator,
                fold_index=None,
                train_end=None,
                test_start=None,
                test_end=None,
                metrics=aggregate_metrics(per_fold),
            )
        )
    return scores, residuals_by_step


def train_product(
    database: Database,
    actor: User,
    category: str,
    product_name: str,
    series: pd.DataFrame,
    settings: ForecastSettings,
    horizon: int | None = None,
) -> TrainingReport:
    """Backtest, fit a final model, persist the artefact and register the new version."""
    enriched = prepare_series(series)
    horizon = int(horizon or settings.horizon)
    window_size = settings.window_size
    folds = rolling_origin_folds(
        len(enriched), window_size, horizon, settings.backtest_folds, settings.min_train_sequences
    )

    set_random_seed(settings.random_seed)
    scores, residuals_by_step = backtest(enriched, folds, horizon, settings)

    observation_count = len(enriched)
    final_model, final_params, _ = _fit_fold_model(
        enriched, observation_count, window_size, horizon, settings
    )
    quantiles = residual_quantiles(
        residuals_by_step, settings.interval_lower, settings.interval_upper
    )

    hyperparameters = {
        "epochs": settings.epochs,
        "batch_size": settings.batch_size,
        "lstm_units": settings.lstm_units,
        "validation_split": settings.validation_split,
        "random_seed": settings.random_seed,
        "backtest_folds": len(folds),
        "min_train_sequences": settings.min_train_sequences,
        "interval_lower": settings.interval_lower,
        "interval_upper": settings.interval_upper,
    }

    with database.transaction() as connection:
        models = ForecastModelRepository(connection)
        version = models.next_version(category, product_name)
        artifact = artifact_path_for(settings, category, product_name, version)
        save_artifact(final_model, artifact)
        record = models.register(
            category=category,
            product_name=product_name,
            version=version,
            horizon=horizon,
            window_size=window_size,
            feature_set=FEATURES,
            train_start=_iso(enriched.index[0]),
            train_end=_iso(enriched.index[-1]),
            observation_count=observation_count,
            scaler_params=final_params.to_dict(),
            hyperparameters=hyperparameters,
            interval_residuals=quantiles,
            artifact_path=str(artifact),
            artifact_sha256=sha256_of(artifact),
            code_version=code_version(),
            actor_user_id=actor.id,
            actor_username=actor.username,
        )
        ForecastEvaluationRepository(connection).record_many(
            record.id, [score.as_row() for score in scores]
        )

    return TrainingReport(model=record, fold_count=len(folds), scores=tuple(scores))
