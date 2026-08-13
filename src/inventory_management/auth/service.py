from __future__ import annotations

from ..db.engine import Database
from ..db.models import User
from ..db.repositories import UserRepository
from ..errors import ValidationError
from .passwords import hash_password
from .roles import Role, coerce_role


def authenticate(database: Database, username: str, password: str) -> User | None:
    if not username or not password:
        return None
    from .passwords import verify_password

    with database.connection() as connection:
        user = UserRepository(connection).get_by_username(username.strip())
    if user is None or not user.is_active:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return User(
        id=user.id,
        username=user.username,
        role=user.role,
        is_active=user.is_active,
        password_hash="",
    )


def create_user(database: Database, username: str, password: str, role: Role | str) -> User:
    resolved_role = coerce_role(role)
    cleaned = (username or "").strip()
    if not cleaned:
        raise ValidationError("Username must not be empty.")
    password_hash = hash_password(password)
    with database.transaction() as connection:
        return UserRepository(connection).create(cleaned, password_hash, resolved_role)


def bootstrap_admin_if_empty(database: Database, username: str | None, password: str | None) -> User | None:
    if not username or not password:
        return None
    with database.connection() as connection:
        if UserRepository(connection).count() > 0:
            return None
    return create_user(database, username, password, Role.INVENTORY_MANAGER)
