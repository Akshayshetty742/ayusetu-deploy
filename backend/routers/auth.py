"""Authentication endpoints with HTTP-only configurable SameSite session cookies."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, field_validator

from backend.auth import (
    authenticate_user,
    create_session,
    register_user,
    revoke_session,
)
from backend.config import SESSION_COOKIE_NAME, SESSION_TTL_HOURS
from backend.database import open_db
from backend.deps import get_current_user, get_db_path

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/auth", tags=["auth"])

COOKIE_SECURE = os.environ.get("AYUSETU_COOKIE_SECURE", "false").lower() == "true"


def _parse_cookie_samesite(raw: Optional[str], secure: bool) -> Literal["lax", "strict", "none"]:
    value = (raw or "lax").strip().lower()
    if value not in ("lax", "strict", "none"):
        return "lax"
    if value == "none" and not secure:
        return "lax"
    return value  # type: ignore[return-value]


COOKIE_SAMESITE: Literal["lax", "strict", "none"] = _parse_cookie_samesite(
    os.environ.get("AYUSETU_COOKIE_SAMESITE"),
    COOKIE_SECURE,
)


class RegisterPayload(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field(default="", max_length=120)

    @field_validator("email", mode="before")
    @classmethod
    def _normalize_email(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value


class LoginPayload(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email", mode="before")
    @classmethod
    def _normalize_email(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value


def _set_session_cookie(response: Response, raw_token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite=COOKIE_SAMESITE,
        secure=COOKIE_SECURE,
        max_age=SESSION_TTL_HOURS * 3600,
        path="/",
    )


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(payload: RegisterPayload, request: Request, response: Response) -> Dict[str, Any]:
    db_path = get_db_path(request)
    try:
        user = register_user(
            payload.email,
            payload.password,
            payload.full_name,
            db_path=db_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (sqlite3.Error, RuntimeError) as exc:
        logger.exception("Database error during registration for email=%s", payload.email)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save account due to a server database error.",
        ) from exc

    raw_token, expires_at = create_session(user["id"], db_path=db_path)
    _set_session_cookie(response, raw_token)
    return {"user": user, "expires_at": expires_at}


@router.post("/login")
def login(payload: LoginPayload, request: Request, response: Response) -> Dict[str, Any]:
    db_path = get_db_path(request)
    try:
        user = authenticate_user(payload.email, payload.password, db_path=db_path)
    except sqlite3.Error as exc:
        logger.exception("Database error during login for email=%s", payload.email)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to verify credentials due to a server database error.",
        ) from exc
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    raw_token, expires_at = create_session(user["id"], db_path=db_path)
    _set_session_cookie(response, raw_token)
    return {"user": user, "expires_at": expires_at}


@router.post("/logout")
def logout(
    request: Request,
    response: Response,
    session_token: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE_NAME),
) -> Dict[str, Any]:
    if session_token:
        revoke_session(session_token, db_path=get_db_path(request))
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        samesite=COOKIE_SAMESITE,
        secure=COOKIE_SECURE,
    )
    return {"logged_out": True}


@router.get("/me")
def me(
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        prof = conn.execute(
            "SELECT goal, experience_level, target_weekly_workouts, daily_calorie_target, "
            "daily_protein_target, units, voice_enabled, notes, age, height_cm, weight_kg, "
            "preferred_exercises, available_equipment, limitations, updated_at "
            "FROM user_profiles WHERE user_id = ?",
            (user["id"],),
        ).fetchone()
    prof_dict = dict(prof) if prof else None
    if prof_dict is not None:
        for k in ("preferred_exercises", "available_equipment"):
            raw = prof_dict.get(k)
            if isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                    prof_dict[k] = parsed if isinstance(parsed, list) else []
                except json.JSONDecodeError:
                    prof_dict[k] = []
    return {
        "user": user,
        "profile": prof_dict,
    }
