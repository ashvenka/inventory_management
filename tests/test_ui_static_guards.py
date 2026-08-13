from __future__ import annotations

import ast

from conftest import PROJECT_ROOT

UI_DIR = PROJECT_ROOT / "src" / "inventory_management" / "ui"
DOMAIN_DIR = PROJECT_ROOT / "src" / "inventory_management" / "domain"
FORECASTING_DIR = PROJECT_ROOT / "src" / "inventory_management" / "forecasting"
SERVICES_DIR = PROJECT_ROOT / "src" / "inventory_management" / "services"
TRAINING_CALLS = {"train_model", "train_product", "train_and_register", "fit", "build_model"}


def called_names(source: str) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute):
            names.add(node.func.attr)
        elif isinstance(node.func, ast.Name):
            names.add(node.func.id)
    return names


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


def test_the_training_pipeline_fits_scalers_on_the_training_window_only():
    source = (FORECASTING_DIR / "pipeline.py").read_text()

    fitting_lines = [line for line in source.splitlines() if "fit_scaler_params(" in line]
    assert fitting_lines
    assert all("train_rows" in line for line in fitting_lines)


def test_no_screen_trains_a_model():
    for module in sorted(UI_DIR.glob("*.py")):
        assert not called_names(module.read_text()) & TRAINING_CALLS, module.name


def test_the_forecast_screen_loads_a_registered_version_instead_of_training_one():
    source = (UI_DIR / "forecasting.py").read_text()

    assert "cache_resource" not in source
    assert "provenance_for(" in source
    assert "forecast_with_intervals(" in source


def test_the_forecast_download_carries_the_prediction_interval():
    service = (SERVICES_DIR / "forecasting.py").read_text()
    screen = (UI_DIR / "forecasting.py").read_text()

    for column in ("Lower Bound", "Upper Bound", "Predicted Sales"):
        assert column in service
    assert "fill_between" in screen
    assert "to_csv(index=False)" in screen


def test_the_forecast_screen_degrades_when_the_optional_dependency_is_missing():
    source = (UI_DIR / "forecasting.py").read_text()

    assert "tensorflow_available()" in source
    assert "tensorflow" not in source.replace("tensorflow_available", "")


def test_no_screen_renders_before_authentication():
    source = (PROJECT_ROOT / "app.py").read_text()
    lines = [line.strip() for line in source.splitlines()]

    login_index = next(index for index, line in enumerate(lines) if "login.render_login(database)" in line)
    guard_index = next(index for index, line in enumerate(lines) if line == "if user is None:")
    tabs_index = next(index for index, line in enumerate(lines) if "st.tabs(" in line)

    assert guard_index < login_index < tabs_index
    assert lines[login_index + 1] == "return"
