from __future__ import annotations

import pandas as pd
import streamlit as st

from ..domain.inventory import valuation_split

DETAIL_COLUMNS = ["ProductName", "CategoryName", "Quantity", "ProductPrice", "TotalValue", "IsExpired"]
EXPORT_COLUMNS = [
    "ProductID",
    "ProductName",
    "CategoryName",
    "Quantity",
    "ProductPrice",
    "ProductExpiry",
    "TotalValue",
    "IsExpired",
]


def render(products_df: pd.DataFrame, as_of: pd.Timestamp) -> None:
    st.header("Inventory Valuation & Category-wise Summary")
    if products_df.empty:
        st.info("No products in the catalogue yet.")
        return

    summary = valuation_split(products_df, as_of)

    value_col1, value_col2 = st.columns(2)
    value_col1.metric("Sellable Inventory Value", f"{summary.sellable_value:,.2f}")
    value_col2.metric("Expired Inventory Value", f"{summary.expired_value:,.2f}")

    st.subheader("Detailed Inventory Valuation")
    st.dataframe(products_df[DETAIL_COLUMNS])

    st.subheader("Category-wise Summary (Sellable Stock Only)")
    st.dataframe(summary.category_summary)

    st.download_button(
        label="Download Inventory Data as CSV",
        data=products_df[EXPORT_COLUMNS].to_csv(index=False),
        file_name="inventory_data.csv",
        mime="text/csv",
    )
