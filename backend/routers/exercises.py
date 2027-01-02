"""Parameterized endpoints for rule-based exercise analyzers.

Supports: Push-ups, Bicep Curls, Lunges, Plank (hold timer), and Jumping Jacks.
"""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)

from backend.analyzers.base import RepResult, SessionSummary, get_analyzer_registry
from backend.analyzers.bicep_curls import BicepCurlAnalyzer  # noqa: F401
from backend.analyzers.jumping_jacks import JumpingJackAnalyzer  # noqa: F401
from backend.analyzers.lunges import EXERCISE_DISCLAIMER, LungeAnalyzer  # noqa: F401
from backend.analyzers.plank import PlankAnalyzer  # noqa: F401
from backend.analyzers.pushups import PushupAnalyzer  # noqa: F401
from backend.auth import validate_session
from backend.config import SESSION_COOKIE_NAME
from backend.database import add_workout_rep, create_workout_session, open_db
from backend.deps import get_current_user, get_db_path, get_pose_service

router = APIRouter(prefix="/api/analyze/exercise", tags=["exercises"])

SUPPORTED_RULE_EXERCISES = (
    "pushups",
    "bicep_curls",
    "lunges",
    "plank",
    "jumping_jacks",
)
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 1024 * 1024


def _make_analyzer(exercise_name: str):
    key = exercise_name.lower()
    if key not in SUPPORTED_RULE_EXERCISES:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unsupported exercise '{exercise_name}'. Supported: {list(SUPPORTED_RULE_EXERCISES)}",
        )
    registry = get_analyzer_registry()
    return registry[key]()


def _serialize_rep(r: RepResult) -> Dict[str, Any]:
    return {
        "rep_number": r.rep_number,
        "start_frame": r.start_frame,
        "inflection_frame": r.inflection_frame,
        "end_frame": r.end_frame,
        "duration_seconds": r.duration_seconds,
        "min_primary_angle": r.min_primary_angle,
        "depth_quality": r.depth_quality,
        "warnings": r.warnings,
        "extra": r.extra,
    }


def _persist_exercise_session(
    user_id: int,
    source_type: str,
    summary: SessionSummary,
    db_path: Optional[str],
    notes: str = "",
) -> Dict[str, Any]:
    sid = create_workout_session(
        user_id=user_id,
        exercise_name=summary.exercise_name,
        source_type=source_type,
        capture_fps=summary.capture_fps,
        model_key="geometric_rule_verifier",
        model_version=f"{summary.exercise_name}_geom_v1",
        fps_mismatch_warning=False,
        notes=notes,
        db_path=db_path,
    )
    ended_dt = datetime.now(timezone.utc)
    started_dt = ended_dt - timedelta(seconds=max(float(summary.duration_seconds), 0.0))
    started_at = started_dt.strftime("%Y-%m-%d %H:%M:%S")
    ended_at = ended_dt.strftime("%Y-%m-%d %H:%M:%S")
    with open_db(db_path) as conn:
        conn.execute(
            """
            UPDATE workout_sessions
            SET started_at = ?, ended_at = ?, duration_seconds = ?, total_reps = ?,
                fsm_valid_reps = ?, ml_scored_reps = 0, avg_ml_prob_good = NULL
            WHERE id = ?
            """,
            (
                started_at,
                ended_at,
                float(summary.duration_seconds),
                int(summary.total_reps),
                int(summary.valid_reps),
                sid,
            ),
        )
        conn.commit()

    reps_out: List[Dict[str, Any]] = []
    for r in summary.reps:
        add_workout_rep(
            session_id=sid,
            rep_number=r.rep_number,
            start_frame=r.start_frame,
            inflection_frame=r.inflection_frame,
            end_frame=r.end_frame,
            min_knee_angle=r.min_primary_angle,
            depth_quality=r.depth_quality,
            duration_seconds=r.duration_seconds,
            max_torso_incline=r.extra.get("max_torso_incline"),
            min_valgus_ratio=r.extra.get("min_body_line_angle"),
            fsm_warnings=r.warnings,
            ml_status="unavailable",
            ml_reason="Rule-based geometric analyzer (not ML-trained).",
            ml_model_key="geometric_rule_verifier",
            db_path=db_path,
        )
        reps_out.append(_serialize_rep(r))

    is_hold = bool(summary.metadata.get("is_hold_exercise", False))
    hold_seconds = summary.metadata.get("hold_seconds")
    longest_hold_seconds = summary.metadata.get("longest_hold_seconds")

    result_payload: Dict[str, Any] = {
        "session_id": sid,
        "exercise_name": summary.exercise_name,
        "verifier_type": "geometric_rule_based_not_ml",
        "source_type": source_type,
        "duration_seconds": summary.duration_seconds,
        "capture_fps": summary.capture_fps,
        "total_reps": summary.total_reps,
        "valid_reps": summary.valid_reps,
        "frames_seen": summary.metadata.get("frames_seen", 0),
        "frames_detected": summary.metadata.get("frames_detected", 0),
        "reps": reps_out,
        "disclaimer": EXERCISE_DISCLAIMER,
    }
    if is_hold:
        result_payload["is_hold_exercise"] = True
        result_payload["hold_seconds"] = hold_seconds
        result_payload["longest_hold_seconds"] = longest_hold_seconds
    return result_payload


@router.get("/list")
def list_rule_exercises(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    return {
        "exercises": [
            {
                "exercise_key": "pushups",
                "display_name": "Push-Ups",
                "camera_tip": "Side view for Push-Up — show shoulder, elbow, wrist, hip, and ankle line.",
                "primary_metric": "Elbow Angle",
                "is_hold_exercise": False,
                "verifier_type": "geometric_rule_based_not_ml",
            },
            {
                "exercise_key": "bicep_curls",
                "display_name": "Bicep Curls",
                "camera_tip": "Front view for Bicep Curl — keep shoulders, elbows, wrists, and hips visible.",
                "primary_metric": "Elbow Angle",
                "is_hold_exercise": False,
                "verifier_type": "geometric_rule_based_not_ml",
            },
            {
                "exercise_key": "lunges",
                "display_name": "Lunges",
                "camera_tip": "Side view for Lunge — show front/back knees and upright torso.",
                "primary_metric": "Front Knee Angle",
                "is_hold_exercise": False,
                "verifier_type": "geometric_rule_based_not_ml",
            },
            {
                "exercise_key": "plank",
                "display_name": "Plank",
                "camera_tip": "Side view for Plank — keep shoulder, hip, and ankle near horizontal.",
                "primary_metric": "Body Line Angle",
                "is_hold_exercise": True,
                "verifier_type": "geometric_rule_based_not_ml",
            },
            {
                "exercise_key": "jumping_jacks",
                "display_name": "Jumping Jacks",
                "camera_tip": "Front view for Jumping Jack — keep full body from head to ankles visible.",
                "primary_metric": "Arm Abduction",
                "is_hold_exercise": False,
                "verifier_type": "geometric_rule_based_not_ml",
            },
        ],
        "disclaimer": EXERCISE_DISCLAIMER,
    }


@router.post("/{exercise_name}/upload")
async def upload_rule_exercise(
    exercise_name: str,
    request: Request,
    file: UploadFile = File(...),
    notes: str = Query(default="", max_length=500),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    analyzer = _make_analyzer(exercise_name)
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video format '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )

    tmp_path: Optional[str] = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix=f"ayusetu_{exercise_name.lower()}_", suffix=ext)
        total_bytes = 0
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds 100 MB limit.")
                out.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        pose_service = get_pose_service(request)
        try:
            summary = await asyncio.to_thread(analyzer.analyze_video_file, tmp_path, pose_service)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid or unreadable video: {exc}") from exc

        return await asyncio.to_thread(
            _persist_exercise_session,
            user["id"],
            "upload",
            summary,
            get_db_path(request),
            notes,
        )
    finally:
        await file.close()
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@router.websocket("/{exercise_name}/live")
async def live_rule_exercise_ws(websocket: WebSocket, exercise_name: str) -> None:
    key = exercise_name.lower()
    if key not in SUPPORTED_RULE_EXERCISES:
        await websocket.close(code=4404, reason="Unsupported exercise")
        return

    token = websocket.cookies.get(SESSION_COOKIE_NAME)
    db_path = getattr(websocket.app.state, "db_path", None)
    user = validate_session(token or "", db_path=db_path)
    if user is None:
        await websocket.close(code=4401, reason="Authentication required")
        return

    await websocket.accept()
    pose_service = getattr(websocket.app.state, "pose_service", None)
    if pose_service is None:
        from backend.services.pose_service import PoseLandmarkerService

        pose_service = PoseLandmarkerService()
        websocket.app.state.pose_service = pose_service

    analyzer = get_analyzer_registry()[key]()
    analyzer.reset(fps=10.0)
    frame_idx = 0
    saved: Optional[Dict[str, Any]] = None
    save_started = False

    try:
        while True:
            msg = await websocket.receive_json()
            msg_type = msg.get("type", "frame")

            if msg_type == "reset":
                analyzer.reset(fps=float(msg.get("fps") or 10.0))
                frame_idx = 0
                await websocket.send_json({"type": "reset_ok"})
                continue

            if msg_type == "stop":
                summary = analyzer.finalize_session()
                has_data = summary.total_reps > 0 or float(summary.metadata.get("hold_seconds", 0.0)) > 0
                if has_data and not save_started:
                    save_started = True
                    saved = await asyncio.to_thread(
                        _persist_exercise_session,
                        user["id"],
                        "webcam",
                        summary,
                        db_path,
                    )
                await websocket.send_json(
                    {
                        "type": "session_complete",
                        "saved": saved is not None,
                        "summary": saved or {
                            "total_reps": 0,
                            "valid_reps": 0,
                            "duration_seconds": summary.duration_seconds,
                            "hold_seconds": summary.metadata.get("hold_seconds"),
                            "is_hold_exercise": bool(summary.metadata.get("is_hold_exercise", False)),
                            "disclaimer": EXERCISE_DISCLAIMER,
                        },
                    }
                )
                break

            b64_data = msg.get("data", "")
            if "," in b64_data:
                b64_data = b64_data.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(b64_data)
            except Exception:
                await websocket.send_json({"type": "error", "detail": "Invalid base64 frame data."})
                continue

            ts = float(msg.get("timestamp_s", frame_idx / analyzer.fps))
            landmarks = await asyncio.to_thread(pose_service.detect_image_bytes, raw_bytes)
            analysis = analyzer.process_landmarks(landmarks, frame_idx, ts)
            frame_idx += 1

            await websocket.send_json(
                {
                    "type": "frame_result",
                    "frame_index": analysis.frame_index,
                    "phase": analysis.phase,
                    "rep_count": analysis.rep_count,
                    "primary_angle": analysis.primary_angle_deg,
                    "cues": analysis.cues,
                    "metrics": analysis.metrics,
                    "landmarks": (
                        [[round(float(v), 4) for v in row] for row in landmarks]
                        if landmarks is not None
                        else None
                    ),
                    "completed_rep": (
                        _serialize_rep(analysis.completed_rep)
                        if analysis.completed_rep is not None
                        else None
                    ),
                    "disclaimer": EXERCISE_DISCLAIMER,
                }
            )
    except WebSocketDisconnect:
        if not save_started and saved is None:
            summary = analyzer.finalize_session()
            has_data = summary.total_reps > 0 or float(summary.metadata.get("hold_seconds", 0.0)) > 0
            if has_data:
                save_started = True
                await asyncio.to_thread(
                    _persist_exercise_session,
                    user["id"],
                    "webcam",
                    summary,
                    db_path,
                    "Auto-saved on disconnect",
                )
