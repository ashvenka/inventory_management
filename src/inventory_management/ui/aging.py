from __future__ import annotations

import pandas as pd
import streamlit as st

from ..auth.roles import Permission, has_permission
from ..config import Settings
from ..db.engine import Database
from ..db.models import User
from ..domain.inventory import classify_expiry, low_stock_mask
from ..errors import InventoryError
from ..services.catalog import load_recent_movements
from ..services.restock import record_restock
from ..services.writeoff import write_off_expired

MOVEMENT_LOG_LIMIT = 50


def render(
    database: Database,
    user: User,
    products_df: pd.DataFrame,
    as_of: pd.Timestamp,
    settings: Settings,
) -> None:
    st.header("Inventory Aging Report")

    for key in ("restock_message", "writeoff_message"):
        message = st.session_state.pop(key, None)
        if message:
            st.success(message)

    if products_df.empty:
        st.info("No products in the catalogue yet.")
        return

    expiry_threshold = st.slider(
        "Expiry Threshold (days)", min_value=1, max_value=365, value=settings.expiry_threshold_days
    )
    low_stock_limit = st.slider(
        "Low Stock Threshold (units)", min_value=1, max_value=100, value=settings.low_stock_threshold
    )

    expired_mask, nearing_mask = classify_expiry(products_df, as_of, expiry_threshold)
    low_stock = low_stock_mask(products_df, low_stock_limit)

    expired_df = products_df[expired_mask]
    nearing_expiry_df = products_df[nearing_mask]
    low_stock_df = products_df[low_stock]
    restock_df = products_df[nearing_mask | low_stock]

    st.subheader("Expired Products (Write-off Required)")
    st.dataframe(expired_df[["ProductName", "CategoryName", "ProductExpiry", "Quantity", "TotalValue"]])

    if has_permission(user, Permission.WRITE_OFF):
        if st.button("Write Off Expired Stock", disabled=expired_df.empty):
            try:
                result = write_off_expired(database, user, as_of.date())
            except InventoryError as error:
                st.error(str(error))
            else:
                st.session_state["writeoff_message"] = result.message
                st.rerun()
    else:
        st.caption("Writing off expired stock requires the inventory manager role.")

    st.subheader("Products Nearing Expiry")
    st.dataframe(nearing_expiry_df[["ProductName", "CategoryName", "ProductExpiry", "Quantity"]])

    st.subheader("Low Stock Products")
    st.dataframe(low_stock_df[["ProductName", "CategoryName", "Quantity"]])

    st.subheader("Restock Recommended Products")
    st.dataframe(restock_df[["ProductName", "CategoryName", "ProductExpiry", "Quantity"]])

    if has_permission(user, Permission.RESTOCK):
        restock_options = restock_df["ProductName"].tolist()
        selected_products = st.multiselect("Products to Restock", restock_options, default=restock_options)
        restock_quantity = st.number_input("Quantity to Add per Product", min_value=1, value=100)
        if st.button("Restock Now"):
            selected_ids = restock_df[restock_df["ProductName"].isin(selected_products)]["ProductID"].tolist()
            try:
                result = record_restock(database, user, selected_ids, int(restock_quantity))
            except InventoryError as error:
                st.warning(str(error))
            else:
                st.session_state["restock_message"] = result.message
                st.rerun()
    else:
        st.caption("Restocking requires the inventory manager role.")

    movements_df = load_recent_movements(database, MOVEMENT_LOG_LIMIT)
    if not movements_df.empty:
        st.subheader("Stock Movement Log")
        st.dataframe(movements_df)
        st.download_button(
            label="Download Stock Movement Log",
            data=movements_df.to_csv(index=False),
            file_name="stock_movements.csv",
            mime="text/csv",
        )
