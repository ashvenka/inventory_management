from __future__ import annotations

from ..errors import ValidationError

MINIMUM_PASSWORD_LENGTH = 8


def _context():
    from passlib.context import CryptContext

    return CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    if password is None or len(password) < MINIMUM_PASSWORD_LENGTH:
        raise ValidationError(
            f"Password must be at least {MINIMUM_PASSWORD_LENGTH} characters long."
        )
    return _context().hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    if not password or not password_hash:
        return False
    try:
        return bool(_context().verify(password, password_hash))
    except ValueError:
        return False
