from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("streamlit", "tensorflow", "sklearn", "matplotlib")

SNIPPET = """
import sys

import inventory_management.config
import inventory_management.domain.backtest
import inventory_management.domain.baselines
import inventory_management.domain.forecasting
import inventory_management.domain.intervals
import inventory_management.domain.inventory
import inventory_management.db.repositories
import inventory_management.forecasting.pipeline
import inventory_management.forecasting.registry
import inventory_management.services.forecasting
import inventory_management.services.sales

loaded = [name for name in {forbidden!r} if name in sys.modules]
if loaded:
    raise SystemExit("unexpected heavy imports: " + ", ".join(loaded))
"""


def test_domain_and_services_import_without_ui_or_ml_dependencies():
    result = subprocess.run(
        [sys.executable, "-c", SNIPPET.format(forbidden=FORBIDDEN)],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )

    assert result.returncode == 0, result.stdout + result.stderr
