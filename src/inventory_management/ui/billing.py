from __future__ import annotations

import pandas as pd
import streamlit as st

from ..db.engine import Database
from ..db.models import User
from ..errors import InventoryError
from ..services.sales import record_sale


def render(database: Database, user: User, products_df: pd.DataFrame) -> None:
    st.header("Inventory Management - Billing Form")

    billing_message = st.session_state.pop("billing_message", None)
    if billing_message:
        st.success(billing_message)

    if products_df.empty:
        st.info("No products in the catalogue yet.")
        return

    col1, col2 = st.columns(2)
    with col1:
        category = st.selectbox("Product Category", products_df["CategoryName"].dropna().unique())
        filtered_products = products_df[products_df["CategoryName"] == category]
        product_name = st.selectbox("Product", filtered_products["ProductName"].unique())

    selected_product = filtered_products[filtered_products["ProductName"] == product_name].iloc[0]
    available_quantity = int(selected_product["Quantity"])
    catalogue_price = float(selected_product["ProductPrice"])

    with col2:
        st.metric("Available Stock", f"{available_quantity} units")
        st.caption(f"Catalogue price: {catalogue_price:.2f}")

    if selected_product["IsExpired"]:
        st.warning("This product is past its expiry date and should not be sold.")

    if available_quantity < 1:
        st.error("This product is out of stock and cannot be billed.")
        return

    with st.form("billing_form"):
        form_col1, form_col2 = st.columns(2)
        with form_col1:
            quantity = st.number_input("Quantity", min_value=1, max_value=available_quantity, value=1)
        with form_col2:
            price_per_unit = st.number_input("Price per Unit", min_value=0.0, value=catalogue_price)
            sale_date = st.date_input("Date of Sale")
        submitted = st.form_submit_button("Submit Sale")

    if not submitted:
        return

    try:
        result = record_sale(
            database,
            user,
            str(selected_product["ProductID"]),
            int(quantity),
            float(price_per_unit),
            sale_date,
        )
    except InventoryError as error:
        st.error(str(error))
        return

    st.session_state["billing_message"] = result.message
    st.rerun()
