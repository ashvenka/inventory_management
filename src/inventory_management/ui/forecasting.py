from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ..db.engine import Database
from ..db.models import User
from ..domain.forecasting import seasonal_features
from ..errors import InventoryError
from ..forecasting.model import tensorflow_available
from ..services.forecasting import (
    comparison_frame,
    evaluations_for,
    forecast_with_intervals,
    provenance_for,
)
from .charts import render_figure

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
TRAINING_COMMAND = "python -m scripts.train_forecast --as-user <analyst> --product"


def render_forecast(
    database: Database, user: User, sales_df: pd.DataFrame, category: str, product_name: str
) -> None:
    st.subheader("Future Sales Forecast")

    if not tensorflow_available():
        st.info(
            "Demand forecasts are unavailable because the optional forecasting dependency is not "
            'installed. Install it with `pip install -e ".[forecast]"`. Every other report on this '
            "page still works."
        )
        return

    provenance = provenance_for(database, category, product_name, sales_df)
    if provenance is None:
        st.warning(
            f"No model has been trained for {product_name} yet. Models are trained offline: "
            f"`{TRAINING_COMMAND} \"{product_name}\"`."
        )
        return

    try:
        forecast_df, record = forecast_with_intervals(
            database, user, category, product_name, sales_df
        )
    except InventoryError as error:
        st.warning(str(error))
        return

    version, trained, window = st.columns(3)
    version.metric("Model version", f"v{record.version}")
    trained.metric("Trained at", record.trained_at[:10])
    window.metric("Horizon (months)", record.horizon)
    st.caption(
        f"Trained on {record.observation_count} observations from {record.train_start} to "
        f"{record.train_end} by {record.actor_username} (code {record.code_version})."
    )
    if provenance.is_stale:
        st.warning(
            f"Sales have been recorded up to {provenance.latest_observation}, after the training "
            f"window ended on {record.train_end}. Retrain to pick up the newer observations."
        )

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(forecast_df["Date"], forecast_df["Predicted Sales"], label="Predicted Sales")
    ax.fill_between(
        forecast_df["Date"],
        forecast_df["Lower Bound"],
        forecast_df["Upper Bound"],
        alpha=0.2,
        color="tab:blue",
        label="Prediction interval",
    )
    ax.set_title(f"Future Sales Forecast ({product_name})")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    ax.grid(True)
    render_figure(fig, "Download Future Sales Forecast Graph", "future_sales_forecast.png")

    st.download_button(
        label="Download Forecast Data",
        data=forecast_df.to_csv(index=False),
        file_name=f"forecast_{product_name}.csv",
        mime="text/csv",
    )

    metrics = comparison_frame(evaluations_for(database, record.id))
    if not metrics.empty:
        st.caption("Backtest accuracy of this version against the baselines, on identical folds.")
        st.dataframe(metrics, hide_index=True)


def render(database: Database, user: User, sales_df: pd.DataFrame) -> None:
    st.header("Demand Forecasting")

    if sales_df.empty:
        st.info("No sales history available yet. Seed the database to enable forecasting.")
        return

    category = st.sidebar.selectbox("Select Product Category", sales_df["Category"].unique())
    product_name = st.sidebar.selectbox(
        "Select Product", sales_df[sales_df["Category"] == category]["ProductName"].unique()
    )

    df_product = seasonal_features(
        sales_df[(sales_df["Category"] == category) & (sales_df["ProductName"] == product_name)].copy()
    )

    selected_year = st.sidebar.selectbox(
        "Select Year for Seasonal Trend Analysis", sorted(df_product["Year"].unique())
    )

    render_forecast(database, user, sales_df, category, product_name)

    st.subheader("Historical Monthly Sales Trends")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df_product.index, df_product["Sales_Original"], label="Sales")
    ax.set_title(f"Historical Monthly Sales Trends ({product_name})")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    ax.grid(True)
    render_figure(fig, "Download Historical Sales Trends Graph", "historical_sales_trends.png")

    df_year = df_product[df_product["Year"] == selected_year]

    st.subheader(f"Monthly Sales Pattern - {selected_year}")
    monthly_avg = df_year.groupby(df_year.index.month)["Sales_Original"].mean().reindex(range(1, 13))
    monthly_avg.index = MONTH_LABELS
    fig, ax = plt.subplots(figsize=(12, 6))
    monthly_avg.plot(kind="bar", color="skyblue", ax=ax)
    ax.set_title(f"Sales by Month ({product_name} - {selected_year})")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    render_figure(fig, "Download Monthly Sales Pattern Graph", "seasonal_patterns_month.png")

    st.subheader(f"Quarterly Sales Pattern - {selected_year}")
    quarterly_avg = df_year.groupby(df_year.index.quarter)["Sales_Original"].mean().reindex([1, 2, 3, 4])
    fig, ax = plt.subplots(figsize=(12, 6))
    quarterly_avg.plot(kind="bar", color="skyblue", ax=ax)
    ax.set_title(f"Average Sales by Quarter ({product_name} - {selected_year})")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Average Sales")
    render_figure(fig, "Download Quarterly Sales Pattern Graph", "seasonal_patterns_quarter.png")

    st.subheader("Product Comparison in Category")
    fig, ax = plt.subplots(figsize=(12, 6))
    for peer in sales_df[sales_df["Category"] == category]["ProductName"].unique():
        peer_df = sales_df[(sales_df["Category"] == category) & (sales_df["ProductName"] == peer)]
        ax.plot(peer_df.index, peer_df["Sales"], label=peer, alpha=0.5)
    ax.plot(
        df_product.index,
        df_product["Sales_Original"],
        label=f"{product_name} (Selected)",
        color="black",
        linewidth=2,
    )
    ax.set_title(f"Monthly Sales Trends Comparison in {category} Category")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    ax.grid(True)
    render_figure(fig, "Download Product Comparison Graph", "product_comparison.png")
