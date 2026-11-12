"""Cloud-friendly RBAC authentication with PBKDF2-HMAC-SHA256 hashes.

Store user hashes in Streamlit Secrets, never in a public GitHub repository.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Mapping

ITERATIONS = 350_000
ROLE_LABELS = {
    "admin": "Administrator",
    "executive": "Executive / Manager",
    "data_scientist": "Data Scientist",
    "operational_analyst": "Operational Analyst",
}
PERMISSIONS = {
    "admin": {"overview", "ml", "graph", "business", "data", "export", "admin"},
    "executive": {"overview", "ml", "graph", "business"},
    "data_scientist": {"overview", "ml", "graph", "business", "data", "export"},
    "operational_analyst": {"overview", "graph", "business"},
}


def make_hash(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    if len(password) < 12:
        raise ValueError("Password minimal 12 karakter.")
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, ITERATIONS
    )
    return salt.hex(), pwd_hash.hex()


def check_password(password: str, salt_hex: str, password_hash: str) -> bool:
    try:
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(password_hash)
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, ITERATIONS
        )
        return hmac.compare_digest(expected, candidate)
    except (ValueError, TypeError):
        return False


def user_record(users: Mapping, username: str) -> dict | None:
    try:
        record = users.get(username.strip().lower())
        return dict(record) if record else None
    except (AttributeError, TypeError):
        return None


def authenticate(users: Mapping, username: str, password: str) -> dict | None:
    record = user_record(users, username)
    if not record or not record.get("active", True):
        return None
    role = record.get("role")
    if role not in ROLE_LABELS:
        return None
    if check_password(password, record.get("salt", ""), record.get("password_hash", "")):
        return {"username": username.strip().lower(), "role": role}
    return None


def authorized(role: str, action: str) -> bool:
    return action in PERMISSIONS.get(role, set())
