from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from .. import __version__
from ..config import ForecastSettings
from ..db.engine import Database
from ..db.models import ForecastModel
from ..db.repositories import ForecastModelRepository
from ..errors import ModelNotTrained
from .model import ARTIFACT_SUFFIX, load_artifact

SLUG_PATTERN = re.compile(r"[^a-z0-9]+")
GIT_TIMEOUT_SECONDS = 5
CODE_VERSION_ENV_VAR = "INVENTORY_CODE_VERSION"


def slugify(value: str) -> str:
    slug = SLUG_PATTERN.sub("-", str(value).strip().lower()).strip("-")
    return slug or "unnamed"


def artifact_path_for(
    settings: ForecastSettings, category: str, product_name: str, version: int
) -> Path:
    return (
        Path(settings.artifact_dir)
        / slugify(category)
        / slugify(product_name)
        / f"v{int(version)}{ARTIFACT_SUFFIX}"
    )


def code_version() -> str:
    """Package version, refined with the git revision when the checkout is available."""
    override = os.environ.get(CODE_VERSION_ENV_VAR)
    if override:
        return override
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return __version__
    revision = result.stdout.strip()
    return f"{__version__}+{revision}" if result.returncode == 0 and revision else __version__


def current_version(database: Database, category: str, product_name: str) -> ForecastModel | None:
    with database.connection() as connection:
        return ForecastModelRepository(connection).current_for(category, product_name)


def require_current_version(
    database: Database, category: str, product_name: str
) -> ForecastModel:
    record = current_version(database, category, product_name)
    if record is None:
        raise ModelNotTrained(
            f"No forecast model is registered for {product_name!r} in {category!r}."
        )
    return record


def load_current(database: Database, category: str, product_name: str):
    """Return the Keras model of the current version together with its registry row."""
    record = require_current_version(database, category, product_name)
    return load_artifact(record.artifact_path), record
