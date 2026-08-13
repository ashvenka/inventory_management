from __future__ import annotations

from conftest import PROJECT_ROOT

UI_DIR = PROJECT_ROOT / "src" / "inventory_management" / "ui"
DOMAIN_DIR = PROJECT_ROOT / "src" / "inventory_management" / "domain"


def test_figures_are_rendered_from_an_in_memory_buffer_and_closed():
    source = (UI_DIR / "charts.py").read_text()

    assert "st.pyplot(fig)" in source
    assert "io.BytesIO()" in source
    assert "plt.close(fig)" in source


def test_every_chart_is_drawn_on_an_explicit_axes():
    source = (UI_DIR / "forecasting.py").read_text()

    for line in source.splitlines():
        if 'kind="bar"' in line or "kind='bar'" in line:
            assert "ax=ax" in line, line


def test_forecast_horizons_use_month_end_frequency():
    source = (DOMAIN_DIR / "forecasting.py").read_text()

    assert 'freq="ME"' in source


def test_the_forecasting_screen_fits_scalers_on_the_training_window_only():
    source = (UI_DIR / "forecasting.py").read_text()

    fitting_lines = [line for line in source.splitlines() if "fit_scalers(" in line]
    assert fitting_lines
    assert all("train_rows" in line for line in fitting_lines)


def test_no_screen_renders_before_authentication():
    source = (PROJECT_ROOT / "app.py").read_text()
    lines = [line.strip() for line in source.splitlines()]

    login_index = next(index for index, line in enumerate(lines) if "login.render_login(database)" in line)
    guard_index = next(index for index, line in enumerate(lines) if line == "if user is None:")
    tabs_index = next(index for index, line in enumerate(lines) if "st.tabs(" in line)

    assert guard_index < login_index < tabs_index
    assert lines[login_index + 1] == "return"
