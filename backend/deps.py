"""Shared FastAPI dependencies."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import Cookie, HTTPException, Request, status

from backend.auth import validate_session
from backend.config import SESSION_COOKIE_NAME
from backend.services.ml_inference import SquatQualityInferenceService


def get_db_path(request: Request) -> Optional[str]:
    return getattr(request.app.state, "db_path", None)


def get_ml_service(request: Request) -> Optional[SquatQualityInferenceService]:
    return getattr(request.app.state, "ml_service", None)


def get_pose_service(request: Request):
    service = getattr(request.app.state, "pose_service", None)
    if service is None:
        from backend.services.pose_service import PoseLandmarkerService

        service = PoseLandmarkerService()
        request.app.state.pose_service = service
    return service


def get_current_user(
    request: Request,
    session_token: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE_NAME),
) -> Dict[str, Any]:
    if not session_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    user = validate_session(session_token, db_path=get_db_path(request))
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session invalid or expired.",
        )
    return user
