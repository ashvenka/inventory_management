from __future__ import annotations

import argparse
import os
from getpass import getpass

from inventory_management.auth.roles import Role
from inventory_management.auth.service import create_user
from inventory_management.db.engine import Database
from inventory_management.db.migrations import upgrade

PASSWORD_ENV_VAR = "INVENTORY_NEW_USER_PASSWORD"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create an application user.")
    parser.add_argument("--username", required=True)
    parser.add_argument("--role", required=True, choices=[role.value for role in Role])
    args = parser.parse_args(argv)

    database = Database.from_settings()
    upgrade(database)

    password = os.environ.get(PASSWORD_ENV_VAR) or getpass("Password: ")
    user = create_user(database, args.username, password, args.role)
    print(f"created user {user.username} with role {user.role}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
