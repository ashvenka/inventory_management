from __future__ import annotations

import io

import matplotlib.pyplot as plt
import streamlit as st


def render_figure(fig, download_label: str, file_name: str) -> None:
    st.pyplot(fig)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    st.download_button(download_label, buffer.getvalue(), file_name, "image/png")
    plt.close(fig)
