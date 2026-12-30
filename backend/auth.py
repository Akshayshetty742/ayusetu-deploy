"""Authentication & session helpers using bcrypt + SHA-256 hashed DB tokens.

Security properties:
- Passwords hashed with bcrypt and unique per-user random salt.
- Session tokens generated with `secrets.token_urlsafe(32)` (256 bits entropy).
- Only the SHA-256 hash of each session token is persisted in `auth_sessions`,
  so a read-only database leak cannot replay active sessions.
- All comparisons avoid timing leaks (`bcrypt.checkpw`).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import logging
import re
import secrets
import sqlite3
from typing import Any, Dict, Optional, Tuple

import bcrypt

from backend.config import BCRYPT_ROUNDS, SESSION_TTL_HOURS
from backend.database import get_db_path as resolve_db_path, open_db

logger = logging.getLogger(__name__)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LEN = 8
MAX_PASSWORD_BYTES = 72


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _parse_utc(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)


def hash_password(password: str, rounds: int = BCRYPT_ROUNDS) -> str:
    """Hash a plaintext password using bcrypt with a fresh random salt."""
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LEN} characters long.")
    password_bytes = password.encode("utf-8")
    if len(password_bytes) > MAX_PASSWORD_BYTES:
        raise ValueError(f"Password must not exceed {MAX_PASSWORD_BYTES} bytes.")
    salt = bcrypt.gensalt(rounds=rounds)
    return bcrypt.hashpw(password_bytes, salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def hash_session_token(raw_token: str) -> str:
    """Return SHA-256 hex digest of a session token for database storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def normalize_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if not EMAIL_RE.match(cleaned):
        raise ValueError("Invalid email address format.")
    return cleaned


def register_user(
    email: str,
    password: str,
    full_name: str = "",
    *,
    db_path: Optional[str] = None,
    bcrypt_rounds: int = BCRYPT_ROUNDS,
) -> Dict[str, Any]:
    """Create a new user + default profile row. Raises ValueError on duplicate email."""
    clean_email = normalize_email(email)
    pw_hash = hash_password(password, rounds=bcrypt_rounds)
    clean_name = (full_name or "").strip()

    resolved = resolve_db_path(db_path)
    with open_db(resolved) as conn:
        try:
            cur = conn.execute(
                """
                INSERT INTO users (email, full_name, password_hash)
                VALUES (?, ?, ?)
                """,
                (clean_email, clean_name, pw_hash),
            )
            user_id = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO user_profiles (user_id) VALUES (?)",
                (user_id,),
            )
            conn.commit()
        except sqlite3.IntegrityError as exc:
            conn.rollback()
            logger.info("Registration rejected (duplicate email=%s db=%s)", clean_email, resolved)
            raise ValueError("An account with this email already exists.") from exc

        row = conn.execute(
            "SELECT id, email, full_name, role, is_active, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    if row is None:
        logger.error("User id=%d missing after commit on db=%s", user_id, resolved)
        raise RuntimeError("Failed to persist newly registered user account.")
    logger.info("Registered user id=%d email=%s db=%s", user_id, clean_email, resolved)
    return dict(row)


def authenticate_user(
    email: str,
    password: str,
    *,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Verify email + password and return safe user dict (no password_hash) or None."""
    try:
        clean_email = normalize_email(email)
    except ValueError:
        logger.info("Login failed: invalid email format")
        return None

    resolved = resolve_db_path(db_path)
    with open_db(resolved) as conn:
        row = conn.execute(
            "SELECT id, email, full_name, password_hash, role, is_active, created_at "
            "FROM users WHERE LOWER(TRIM(email)) = ?",
            (clean_email,),
        ).fetchone()

    if row is None:
        logger.info("Login failed: no account found for email=%s db=%s", clean_email, resolved)
        return None
    if not bool(row["is_active"]):
        logger.info("Login failed: inactive account id=%d email=%s", int(row["id"]), clean_email)
        return None
    if not verify_password(password, str(row["password_hash"])):
        logger.info("Login failed: password mismatch for id=%d email=%s", int(row["id"]), clean_email)
        return None

    logger.info("Authenticated user id=%d email=%s db=%s", int(row["id"]), clean_email, resolved)
    return {
        "id": int(row["id"]),
        "email": str(row["email"]),
        "full_name": str(row["full_name"]),
        "role": str(row["role"]),
        "is_active": bool(row["is_active"]),
        "created_at": str(row["created_at"]),
    }


def create_session(
    user_id: int,
    *,
    ttl_hours: int = SESSION_TTL_HOURS,
    db_path: Optional[str] = None,
) -> Tuple[str, str]:
    """Create a session token and persist only its SHA-256 hash.

    Returns:
        Tuple of (raw_token, expires_at_utc_str).
    """
    raw_token = secrets.token_urlsafe(32)
    token_hash = hash_session_token(raw_token)
    expires_at = _format_utc(_utc_now() + timedelta(hours=ttl_hours))

    with open_db(db_path) as conn:
        conn.execute(
            """
            INSERT INTO auth_sessions (token_hash, user_id, expires_at)
            VALUES (?, ?, ?)
            """,
            (token_hash, user_id, expires_at),
        )
        conn.commit()
    return raw_token, expires_at


def validate_session(
    raw_token: str,
    *,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Return active user dict if token exists and is unexpired, else None."""
    if not raw_token or not isinstance(raw_token, str):
        return None
    token_hash = hash_session_token(raw_token)

    with open_db(db_path) as conn:
        row = conn.execute(
            """
            SELECT u.id, u.email, u.full_name, u.role, u.is_active, u.created_at,
                   s.id AS session_id, s.expires_at
            FROM auth_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()

        if row is None or not bool(row["is_active"]):
            return None

        if _parse_utc(str(row["expires_at"])) <= _utc_now():
            conn.execute("DELETE FROM auth_sessions WHERE id = ?", (int(row["session_id"]),))
            conn.commit()
            return None

    return {
        "id": int(row["id"]),
        "email": str(row["email"]),
        "full_name": str(row["full_name"]),
        "role": str(row["role"]),
        "is_active": bool(row["is_active"]),
        "created_at": str(row["created_at"]),
    }


def revoke_session(raw_token: str, *, db_path: Optional[str] = None) -> bool:
    """Delete a session by raw token. Returns True if a session was removed."""
    if not raw_token:
        return False
    token_hash = hash_session_token(raw_token)
    with open_db(db_path) as conn:
        cur = conn.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,))
        conn.commit()
        return cur.rowcount > 0


def purge_expired_sessions(*, db_path: Optional[str] = None) -> int:
    """Delete all expired sessions and return count removed."""
    now_str = _format_utc(_utc_now())
    with open_db(db_path) as conn:
        cur = conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now_str,))
        conn.commit()
        return int(cur.rowcount)
