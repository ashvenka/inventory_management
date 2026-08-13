from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..auth.roles import Permission, require_permission
from ..config import ForecastSettings, get_settings
from ..db.engine import Database
from ..db.models import Estimator, ForecastEvaluation, ForecastModel, User
from ..db.repositories import ForecastEvaluationRepository, ForecastModelRepository
from ..domain.forecasting import (
    FEATURES,
    TARGET,
    ScalerParams,
    future_dates,
    invert_scaling,
    scale_with_params,
    seasonal_features,
)
from ..domain.intervals import apply_intervals
from ..errors import ModelNotTrained, ValidationError
from ..forecasting.model import load_artifact
from ..forecasting.pipeline import TrainingReport, train_product
from .catalog import load_sales_history

FORECAST_FRAME_COLUMNS = ["Date", "Predicted Sales", "Lower Bound", "Upper Bound"]
METRIC_FRAME_COLUMNS = ["Estimator", "RMSE", "MAE", "MAPE %", "Observations"]


@dataclass(frozen=True)
class ModelProvenance:
    model: ForecastModel
    latest_observation: str | None

    @property
    def is_stale(self) -> bool:
        if self.latest_observation is None:
            return False
        return str(self.latest_observation) > str(self.model.train_end)


def resolve_forecast_settings(settings: ForecastSettings | None = None) -> ForecastSettings:
    return settings if settings is not None else get_settings().forecast


def series_for(sales: pd.DataFrame, category: str, product_name: str) -> pd.DataFrame:
    """The monthly series of one product, indexed by observation date."""
    if sales.empty:
        raise ValidationError(f"No sales history is available for {product_name!r}.")
    selection = sales[(sales["Category"] == category) & (sales["ProductName"] == product_name)]
    if selection.empty:
        raise ValidationError(f"No sales history is available for {product_name!r}.")
    return selection[[TARGET]].sort_index()


def train_and_register(
    database: Database,
    actor: User,
    category: str,
    product_name: str,
    settings: ForecastSettings | None = None,
    horizon: int | None = None,
    sales: pd.DataFrame | None = None,
) -> TrainingReport:
    """Train a new version of one product's model and register it. Never called from a screen."""
    require_permission(actor, Permission.VIEW_FORECAST)
    resolved = resolve_forecast_settings(settings)
    history = load_sales_history(database) if sales is None else sales
    return train_product(
        database,
        actor,
        category,
        product_name,
        series_for(history, category, product_name),
        resolved,
        horizon=horizon,
    )


def trainable_series(sales: pd.DataFrame) -> list[tuple[str, str]]:
    if sales.empty:
        return []
    pairs = sales[["Category", "ProductName"]].drop_duplicates().itertuples(index=False)
    return sorted((str(row.Category), str(row.ProductName)) for row in pairs)


def current_model_for(
    database: Database, category: str, product_name: str
) -> ForecastModel | None:
    with database.connection() as connection:
        return ForecastModelRepository(connection).current_for(category, product_name)


def evaluations_for(database: Database, model_id: int) -> list[ForecastEvaluation]:
    with database.connection() as connection:
        return ForecastEvaluationRepository(connection).for_model(model_id)


def provenance_for(
    database: Database, category: str, product_name: str, sales: pd.DataFrame
) -> ModelProvenance | None:
    record = current_model_for(database, category, product_name)
    if record is None:
        return None
    latest = None
    if not sales.empty:
        selection = sales[(sales["Category"] == category) & (sales["ProductName"] == product_name)]
        if not selection.empty:
            latest = pd.Timestamp(selection.index.max()).date().isoformat()
    return ModelProvenance(model=record, latest_observation=latest)


def comparison_frame(evaluations: list[ForecastEvaluation]) -> pd.DataFrame:
    """Aggregate candidate-versus-baseline scores, best RMSE first."""
    records = [
        {
            "Estimator": evaluation.estimator,
            "RMSE": round(evaluation.rmse, 2),
            "MAE": round(evaluation.mae, 2),
            "MAPE %": None if evaluation.mape is None else round(evaluation.mape, 2),
            "Observations": evaluation.sample_count,
        }
        for evaluation in evaluations
        if evaluation.is_aggregate
    ]
    frame = pd.DataFrame(records, columns=METRIC_FRAME_COLUMNS)
    if frame.empty:
        return frame
    return frame.sort_values("RMSE").reset_index(drop=True)


def forecast_with_intervals(
    database: Database,
    actor: User,
    category: str,
    product_name: str,
    sales: pd.DataFrame,
) -> tuple[pd.DataFrame, ForecastModel]:
    """Load the registered model and produce a banded forecast. No training happens here."""
    require_permission(actor, Permission.VIEW_FORECAST)
    record = current_model_for(database, category, product_name)
    if record is None:
        raise ModelNotTrained(
            f"No forecast model is registered for {product_name!r} in {category!r}."
        )

    enriched = seasonal_features(series_for(sales, category, product_name))
    if len(enriched) < record.window_size:
        raise ValidationError(
            "The stored model needs a longer recent history than this product currently has."
        )

    params = ScalerParams.from_dict(record.scaler_params)
    scaled = scale_with_params(enriched, params)
    window = scaled[FEATURES].iloc[-record.window_size :].to_numpy(dtype=float)
    model = load_artifact(record.artifact_path)
    prediction = model.predict(window.reshape(1, record.window_size, len(FEATURES)), verbose=0)
    point = invert_scaling(prediction[0], params)

    lower, point, upper = apply_intervals(point, record.interval_residuals)
    frame = pd.DataFrame(
        {
            "Date": future_dates(enriched.index[-1], record.horizon),
            "Predicted Sales": point,
            "Lower Bound": lower,
            "Upper Bound": upper,
        },
        columns=FORECAST_FRAME_COLUMNS,
    )
    return frame, record


def best_estimator(evaluations: list[ForecastEvaluation]) -> str | None:
    aggregates = [evaluation for evaluation in evaluations if evaluation.is_aggregate]
    if not aggregates:
        return None
    return min(aggregates, key=lambda evaluation: evaluation.rmse).estimator


def candidate_beats_baselines(evaluations: list[ForecastEvaluation]) -> bool:
    return best_estimator(evaluations) == Estimator.CANDIDATE
