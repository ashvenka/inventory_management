from __future__ import annotations

import streamlit as st

from ..auth.roles import Role
from ..auth.service import authenticate
from ..db.engine import Database
from ..db.models import User

SESSION_KEY = "authenticated_user"

ROLE_LABELS = {
    Role.CASHIER: "Cashier",
    Role.INVENTORY_MANAGER: "Inventory manager",
    Role.ANALYST: "Analyst",
}


def current_user() -> User | None:
    return st.session_state.get(SESSION_KEY)


def role_label(user: User) -> str:
    try:
        return ROLE_LABELS[user.role_enum]
    except Exception:
        return str(user.role)


def render_login(database: Database) -> None:
    st.title("Inventory Management")
    st.caption("Sign in to continue.")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")

    if submitted:
        user = authenticate(database, username, password)
        if user is None:
            st.error("Invalid username or password.")
            return
        st.session_state[SESSION_KEY] = user
        st.rerun()


def render_account_sidebar(user: User) -> None:
    with st.sidebar:
        st.markdown("### Account")
        st.write(f"{user.username} — {role_label(user)}")
        if st.button("Log out"):
            st.session_state.pop(SESSION_KEY, None)
            st.rerun()


def log_out() -> None:
    st.session_state.pop(SESSION_KEY, None)
