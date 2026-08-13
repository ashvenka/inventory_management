from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ..errors import MigrationError
from .engine import Database, write_transaction

MIGRATION_SUFFIX = ".sql"


def migrations_dir() -> Path:
    return Path(__file__).resolve().parent / "migrations"


@dataclass(frozen=True)
class Migration:
    version: str
    path: Path

    @property
    def sql(self) -> str:
        return self.path.read_text()


def discover_migrations(directory: Path | None = None) -> list[Migration]:
    source = directory or migrations_dir()
    if not source.is_dir():
        raise MigrationError(f"Migration directory {source} does not exist.")
    return [
        Migration(version=path.stem, path=path)
        for path in sorted(source.glob(f"*{MIGRATION_SUFFIX}"))
    ]


def ensure_version_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            applied_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """
    )


def applied_versions(connection: sqlite3.Connection) -> set[str]:
    ensure_version_table(connection)
    rows = connection.execute("SELECT version FROM schema_migrations").fetchall()
    return {row[0] for row in rows}


def split_statements(script: str) -> Iterator[str]:
    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statement = buffer.strip()
            if statement:
                yield statement
            buffer = ""
    remainder = buffer.strip()
    if remainder:
        raise MigrationError(f"Incomplete SQL statement in migration: {remainder[:80]!r}")


def apply_migration(connection: sqlite3.Connection, migration: Migration) -> None:
    with write_transaction(connection):
        for statement in split_statements(migration.sql):
            connection.execute(statement)
        connection.execute(
            "INSERT INTO schema_migrations (version, applied_at) VALUES (?, datetime('now'))",
            (migration.version,),
        )


def upgrade(database: Database, directory: Path | None = None) -> list[str]:
    migrations = discover_migrations(directory)
    applied: list[str] = []
    with database.connection() as connection:
        done = applied_versions(connection)
        for migration in migrations:
            if migration.version in done:
                continue
            apply_migration(connection, migration)
            applied.append(migration.version)
    return applied


def status(database: Database, directory: Path | None = None) -> list[tuple[str, bool]]:
    migrations = discover_migrations(directory)
    with database.connection() as connection:
        done = applied_versions(connection)
    return [(migration.version, migration.version in done) for migration in migrations]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply database migrations.")
    parser.add_argument("command", choices=["upgrade", "status"], nargs="?", default="upgrade")
    args = parser.parse_args(argv)

    database = Database.from_settings()
    if args.command == "status":
        for version, is_applied in status(database):
            print(f"{'applied' if is_applied else 'pending':>8}  {version}")
        return 0

    applied = upgrade(database)
    if applied:
        for version in applied:
            print(f"applied {version}")
    else:
        print("database already up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
