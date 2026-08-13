from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from ..domain.forecasting import (
    FEATURES,
    TARGET,
    TRAIN_FRACTION,
    WINDOW_SIZE,
    create_multivariate_sequences,
    fit_scalers,
    future_dates,
    scale_frame,
    seasonal_features,
    training_split,
)
from ..forecasting.model import train_model
from .charts import render_figure

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@st.cache_resource(show_spinner=False)
def cached_model(cache_key: str, _X_train, _y_train, window_size: int, forecast_horizon: int):
    return train_model(_X_train, _y_train, window_size, forecast_horizon)


def render(sales_df: pd.DataFrame) -> None:
    st.header("Demand Forecasting")

    if sales_df.empty:
        st.info("No sales history available yet. Seed the database to enable forecasting.")
        return

    forecast_horizon = st.sidebar.slider("Select Forecast Horizon (months)", 1, 36, 6)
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

    split = training_split(len(df_product), WINDOW_SIZE, forecast_horizon, TRAIN_FRACTION)
    if not split.is_trainable:
        st.warning("Not enough data to train the model for this product.")
        return

    sales_scaler, other_scaler = fit_scalers(df_product, split.train_rows, MinMaxScaler)
    scaled = scale_frame(df_product, sales_scaler, other_scaler)

    X, y = create_multivariate_sequences(scaled, FEATURES, TARGET, WINDOW_SIZE, forecast_horizon)
    X_train, X_test = X[: split.split], X[split.split :]
    y_train, y_test = y[: split.split], y[split.split :]

    cache_key = f"{category}|{product_name}|{forecast_horizon}|{split.train_rows}"
    model = cached_model(cache_key, X_train, y_train, WINDOW_SIZE, forecast_horizon)

    predicted = sales_scaler.inverse_transform(model.predict(X_test))
    actual = sales_scaler.inverse_transform(y_test)

    horizon_dates = future_dates(scaled.index[-1], forecast_horizon)
    future_prediction = model.predict(np.array([scaled[FEATURES].iloc[-WINDOW_SIZE:].values]))
    future_sales = sales_scaler.inverse_transform(future_prediction)[0]

    rmse = np.sqrt(mean_squared_error(actual.flatten(), predicted.flatten()))
    st.metric("RMSE", f"{rmse:.2f}")

    st.subheader("Future Sales Forecast")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(horizon_dates, future_sales, label="Predicted Sales")
    ax.set_title(f"Future Sales Forecast ({product_name})")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    ax.grid(True)
    render_figure(fig, "Download Future Sales Forecast Graph", "future_sales_forecast.png")

    forecast_df = pd.DataFrame({"Date": horizon_dates, "Predicted Sales": future_sales})
    st.download_button(
        label="Download Forecast Data",
        data=forecast_df.to_csv(index=False),
        file_name=f"forecast_{product_name}.csv",
        mime="text/csv",
    )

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
