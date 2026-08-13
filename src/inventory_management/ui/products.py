from __future__ import annotations

import pandas as pd
import streamlit as st

DISPLAY_COLUMNS = ["ProductName", "CategoryName", "Quantity", "ProductPrice", "ProductExpiry", "IsExpired"]


def render(products_df: pd.DataFrame) -> None:
    st.header("Product & Category Details")
    if products_df.empty:
        st.info("No products in the catalogue yet.")
        return

    category_filter = st.selectbox(
        "Filter by Category", ["All"] + list(products_df["CategoryName"].dropna().unique())
    )
    if category_filter == "All":
        filtered_df = products_df
    else:
        filtered_df = products_df[products_df["CategoryName"] == category_filter]

    st.dataframe(filtered_df[DISPLAY_COLUMNS])
