from __future__ import annotations

import streamlit as st

from inventory_management.auth.roles import Permission, has_permission
from inventory_management.auth.service import bootstrap_admin_if_empty
from inventory_management.clock import business_today
from inventory_management.config import get_settings
from inventory_management.db.engine import Database
from inventory_management.db.migrations import upgrade
from inventory_management.services.catalog import load_products, load_sales_history
from inventory_management.ui import aging, billing, forecasting, login, products, valuation


@st.cache_resource(show_spinner=False)
def get_database() -> Database:
    settings = get_settings()
    database = Database.from_settings(settings)
    upgrade(database)
    bootstrap_admin_if_empty(
        database, settings.bootstrap_admin_username, settings.bootstrap_admin_password
    )
    return database


def main() -> None:
    st.set_page_config(page_title="Inventory Management", layout="wide")
    settings = get_settings()
    database = get_database()

    user = login.current_user()
    if user is None:
        login.render_login(database)
        return

    login.render_account_sidebar(user)

    as_of = business_today()
    products_df = load_products(database, as_of)

    inventory_tab, forecasting_tab = st.tabs(["📦 Inventory Management", "📈 Demand Forecasting"])

    with inventory_tab:
        labels = []
        if has_permission(user, Permission.BILL_SALE):
            labels.append("🧾 Billing")
        labels += ["📦 Product Details", "📊 Valuation & Summary", "⏳ Aging Report"]
        tabs = dict(zip(labels, st.tabs(labels), strict=True))

        if "🧾 Billing" in tabs:
            with tabs["🧾 Billing"]:
                billing.render(database, user, products_df)
        with tabs["📦 Product Details"]:
            products.render(products_df)
        with tabs["📊 Valuation & Summary"]:
            valuation.render(products_df, as_of)
        with tabs["⏳ Aging Report"]:
            aging.render(database, user, products_df, as_of, settings)

    with forecasting_tab:
        if not has_permission(user, Permission.VIEW_FORECAST):
            st.info("Demand forecasting is available to the analyst role.")
        else:
            forecasting.render(database, user, load_sales_history(database))


main()
