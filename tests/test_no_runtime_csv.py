from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

from conftest import PROJECT_ROOT
from inventory_management.services.restock import record_restock
from inventory_management.services.sales import record_sale

SEED_ONLY_MODULES = {
    Path("src/inventory_management/services/seed.py"),
    Path("scripts/seed_from_csv.py"),
}


def python_sources() -> list[Path]:
    sources = sorted((PROJECT_ROOT / "src").rglob("*.py")) + sorted((PROJECT_ROOT / "scripts").rglob("*.py"))
    return sources + [PROJECT_ROOT / "app.py"]


def called_attributes(tree: ast.AST, name: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == name)
            or (isinstance(node.func, ast.Name) and node.func.id == name)
        )
    ]


def test_only_the_seed_importer_reads_a_csv_file():
    offenders = []
    for source in python_sources():
        relative = source.relative_to(PROJECT_ROOT)
        if relative in SEED_ONLY_MODULES:
            continue
        tree = ast.parse(source.read_text())
        if called_attributes(tree, "read_csv"):
            offenders.append(str(relative))

    assert offenders == []


def test_no_module_writes_a_csv_to_disk():
    offenders = []
    for source in python_sources():
        relative = source.relative_to(PROJECT_ROOT)
        tree = ast.parse(source.read_text())
        for call in called_attributes(tree, "to_csv"):
            keywords = {keyword.arg for keyword in call.keywords}
            if call.args or keywords & {"path_or_buf", "path"}:
                offenders.append(f"{relative}:{call.lineno}")

    assert offenders == []


def test_recording_stock_movements_leaves_the_working_tree_unchanged(database, cashier, manager, catalogue):
    if not (PROJECT_ROOT / ".git").exists():
        pytest.skip("not a git checkout")

    def working_tree() -> set[str]:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return set(result.stdout.splitlines())

    before = working_tree()

    record_sale(database, cashier, "P1", 3, 10.0)
    record_restock(database, manager, ["P1"], 7)

    assert working_tree() == before
