from __future__ import annotations

import argparse

from inventory_management.config import get_settings
from inventory_management.db.engine import Database
from inventory_management.db.migrations import upgrade
from inventory_management.db.repositories import UserRepository
from inventory_management.services.seed import seed_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import the read-only seed CSVs into the database.")
    parser.add_argument(
        "--as-user", required=True, help="Username recorded as the actor on opening balances."
    )
    parser.add_argument("--seed-dir", default=None, help="Override the seed data directory.")
    args = parser.parse_args(argv)

    settings = get_settings()
    database = Database.from_settings(settings)
    upgrade(database)

    with database.connection() as connection:
        actor = UserRepository(connection).require_by_username(args.as_user)

    report = seed_all(database, actor, args.seed_dir or settings.seed_dir)
    print(report.message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
