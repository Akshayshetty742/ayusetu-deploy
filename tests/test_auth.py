"""Unit tests for bcrypt authentication and SHA-256 hashed DB sessions."""

from datetime import datetime, timedelta, timezone
import pytest

from backend.auth import (
    authenticate_user,
    create_session,
    hash_password,
    hash_session_token,
    purge_expired_sessions,
    register_user,
    revoke_session,
    validate_session,
    verify_password,
)
from backend.database import init_db, open_db


def test_bcrypt_hashing_unique_salts_and_verification():
    h1 = hash_password("SecurePass#1", rounds=4)
    h2 = hash_password("SecurePass#1", rounds=4)
    assert h1 != h2  # unique random salt per call
    assert h1.startswith("$2")
    assert verify_password("SecurePass#1", h1) is True
    assert verify_password("WrongPass#1", h1) is False
    assert verify_password("", h1) is False

    with pytest.raises(ValueError):
        hash_password("short", rounds=4)


def test_register_authenticate_duplicate_rejection(tmp_path):
    db = str(tmp_path / "auth.db")
    init_db(db)

    u = register_user("User@Example.COM", "ValidPass!123", "Test User", db_path=db, bcrypt_rounds=4)
    assert u["email"] == "user@example.com"
    assert "password_hash" not in u

    # Duplicate email (case-insensitive) rejected
    with pytest.raises(ValueError):
        register_user("user@example.com", "AnotherPass!1", db_path=db, bcrypt_rounds=4)

    # Bad email rejected
    with pytest.raises(ValueError):
        register_user("not-an-email", "ValidPass!123", db_path=db, bcrypt_rounds=4)

    ok = authenticate_user("user@example.com", "ValidPass!123", db_path=db)
    assert ok is not None and ok["id"] == u["id"]
    assert "password_hash" not in ok
    assert authenticate_user("user@example.com", "BadPass!123", db_path=db) is None
    assert authenticate_user("nobody@example.com", "ValidPass!123", db_path=db) is None


def test_session_tokens_stored_hashed_expiry_and_revoke(tmp_path):
    db = str(tmp_path / "sess.db")
    init_db(db)
    u = register_user("sess@example.com", "SessionPass!1", db_path=db, bcrypt_rounds=4)

    raw_token, _ = create_session(u["id"], ttl_hours=24, db_path=db)
    assert len(raw_token) >= 32

    # Confirm raw token is NEVER stored in DB — only its SHA-256 digest
    with open_db(db) as conn:
        row = conn.execute("SELECT token_hash FROM auth_sessions").fetchone()
    assert row is not None
    assert row["token_hash"] != raw_token
    assert row["token_hash"] == hash_session_token(raw_token)

    validated = validate_session(raw_token, db_path=db)
    assert validated is not None and validated["id"] == u["id"]
    assert validate_session("invalid-token", db_path=db) is None

    # Revoke
    assert revoke_session(raw_token, db_path=db) is True
    assert validate_session(raw_token, db_path=db) is None
    assert revoke_session(raw_token, db_path=db) is False

    # Expired session rejected and purged
    expired_token, _ = create_session(u["id"], ttl_hours=1, db_path=db)
    past = (datetime.now(timezone.utc) - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")
    with open_db(db) as conn:
        conn.execute(
            "UPDATE auth_sessions SET expires_at = ? WHERE token_hash = ?",
            (past, hash_session_token(expired_token)),
        )
        conn.commit()
    assert validate_session(expired_token, db_path=db) is None

    # Create another expired session to test purge
    t2, _ = create_session(u["id"], ttl_hours=1, db_path=db)
    with open_db(db) as conn:
        conn.execute(
            "UPDATE auth_sessions SET expires_at = ? WHERE token_hash = ?",
            (past, hash_session_token(t2)),
        )
        conn.commit()
    assert purge_expired_sessions(db_path=db) == 1
