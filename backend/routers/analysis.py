"""Video upload & WebSocket live squat analysis endpoints."""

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

from backend.analyzers.base import RepResult, SessionSummary
from backend.analyzers.squat import SquatAnalyzer
from backend.auth import validate_session
from backend.config import (
    FALLBACK_MODEL_KEY,
    MODEL_VERSION,
    PRIMARY_MODEL_KEY,
    RESEARCH_DISCLAIMER,
    SESSION_COOKIE_NAME,
    TRAINING_FPS,
)
from backend.database import add_workout_rep, create_workout_session, open_db
from backend.deps import get_current_user, get_db_path, get_ml_service, get_pose_service

router = APIRouter(prefix="/api/analyze", tags=["analysis"])

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
UPLOAD_CHUNK_SIZE = 1024 * 1024


def _validate_model_key(model_key: str) -> str:
    allowed = {PRIMARY_MODEL_KEY, FALLBACK_MODEL_KEY}
    if model_key not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported model_key '{model_key}'. Choose one of: {sorted(allowed)}",
        )
    return model_key


def _persist_session(
    user_id: int,
    source_type: str,
    summary: SessionSummary,
    db_path: Optional[str],
    notes: str = "",
) -> Dict[str, Any]:
    scored_probs = [
        float(r.ml_result["prob_good"])
        for r in summary.reps
        if r.ml_result and r.ml_result.get("status") == "scored" and r.ml_result.get("prob_good") is not None
    ]
    avg_prob = (sum(scored_probs) / len(scored_probs)) if scored_probs else None

    sid = create_workout_session(
        user_id=user_id,
        exercise_name=summary.exercise_name,
        source_type=source_type,
        capture_fps=summary.capture_fps,
        model_key=summary.metadata.get("model_key"),
        model_version=summary.metadata.get("model_version", MODEL_VERSION),
        fps_mismatch_warning=bool(summary.metadata.get("fps_mismatch_warning", False)),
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
                fsm_valid_reps = ?, ml_scored_reps = ?, avg_ml_prob_good = ?
            WHERE id = ?
            """,
            (
                started_at,
                ended_at,
                float(summary.duration_seconds),
                int(summary.total_reps),
                int(summary.valid_reps),
                len(scored_probs),
                round(avg_prob, 6) if avg_prob is not None else None,
                sid,
            ),
        )
        conn.commit()

    rep_dicts: List[Dict[str, Any]] = []
    for r in summary.reps:
        ml = r.ml_result or {}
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
            min_valgus_ratio=r.extra.get("min_valgus_ratio"),
            fsm_warnings=r.warnings,
            ml_status=ml.get("status", "unavailable"),
            ml_reason=ml.get("reason"),
            ml_prob_good=ml.get("prob_good"),
            ml_label=ml.get("label"),
            ml_confidence_flag=ml.get("confidence_flag"),
            ml_model_key=ml.get("model_key"),
            features=r.features,
            db_path=db_path,
        )
        rep_dicts.append(_serialize_rep(r))

    return {
        "session_id": sid,
        "exercise_name": summary.exercise_name,
        "source_type": source_type,
        "duration_seconds": summary.duration_seconds,
        "capture_fps": summary.capture_fps,
        "total_reps": summary.total_reps,
        "fsm_valid_reps": summary.valid_reps,
        "ml_scored_reps": len(scored_probs),
        "avg_ml_prob_good": round(avg_prob, 6) if avg_prob is not None else None,
        "model_key": summary.metadata.get("model_key"),
        "model_version": summary.metadata.get("model_version", MODEL_VERSION),
        "fps_mismatch_warning": bool(summary.metadata.get("fps_mismatch_warning", False)),
        "training_fps": TRAINING_FPS,
        "frames_seen": summary.metadata.get("frames_seen", 0),
        "frames_detected": summary.metadata.get("frames_detected", 0),
        "reps": rep_dicts,
        "disclaimer": RESEARCH_DISCLAIMER,
    }


def _serialize_rep(r: RepResult) -> Dict[str, Any]:
    return {
        "rep_number": r.rep_number,
        "start_frame": r.start_frame,
        "inflection_frame": r.inflection_frame,
        "end_frame": r.end_frame,
        "duration_seconds": r.duration_seconds,
        "min_knee_angle": r.min_primary_angle,
        "depth_quality": r.depth_quality,
        "max_torso_incline": r.extra.get("max_torso_incline"),
        "min_valgus_ratio": r.extra.get("min_valgus_ratio"),
        "active_side": r.extra.get("active_side"),
        "fsm_warnings": r.warnings,
        "ml_result": r.ml_result,
    }


@router.get("/models")
def list_models(request: Request, user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    ml_service = get_ml_service(request)
    return {
        "primary_model_key": PRIMARY_MODEL_KEY,
        "available_models": ml_service.available_models if ml_service else [],
        "model_version": MODEL_VERSION,
        "training_fps": TRAINING_FPS,
        "num_features": len(ml_service.expected_features) if ml_service else 33,
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@router.post("/upload")
async def analyze_upload(
    request: Request,
    file: UploadFile = File(...),
    model_key: str = Query(default=PRIMARY_MODEL_KEY),
    notes: str = Query(default="", max_length=500),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    chosen_model = _validate_model_key(model_key)
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video format '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )

    tmp_path: Optional[str] = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix="ayusetu_upload_", suffix=ext)
        total_bytes = 0
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Video exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024*1024)} MB).",
                    )
                out.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded video file is empty.",
            )

        pose_service = get_pose_service(request)
        ml_service = get_ml_service(request)
        analyzer = SquatAnalyzer(ml_service=ml_service, model_key=chosen_model)

        try:
            summary = await asyncio.to_thread(analyzer.analyze_video_file, tmp_path, pose_service)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid or unreadable video: {exc}",
            ) from exc

        return await asyncio.to_thread(
            _persist_session,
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


@router.websocket("/live")
async def analyze_live_ws(websocket: WebSocket) -> None:
    """WebSocket streaming live webcam frames for dual FSM + ML squat analysis."""
    token = websocket.cookies.get(SESSION_COOKIE_NAME)
    db_path = getattr(websocket.app.state, "db_path", None)
    user = validate_session(token or "", db_path=db_path)
    if user is None:
        await websocket.close(code=4401, reason="Authentication required")
        return

    await websocket.accept()

    model_key = websocket.query_params.get("model_key", PRIMARY_MODEL_KEY)
    if model_key not in {PRIMARY_MODEL_KEY, FALLBACK_MODEL_KEY}:
        model_key = PRIMARY_MODEL_KEY

    ml_service = getattr(websocket.app.state, "ml_service", None)
    pose_service = getattr(websocket.app.state, "pose_service", None)
    if pose_service is None:
        from backend.services.pose_service import PoseLandmarkerService

        pose_service = PoseLandmarkerService()
        websocket.app.state.pose_service = pose_service

    analyzer = SquatAnalyzer(ml_service=ml_service, model_key=model_key)
    analyzer.reset(fps=TRAINING_FPS)
    frame_idx = 0
    saved_session: Optional[Dict[str, Any]] = None
    save_started = False

    try:
        while True:
            msg = await websocket.receive_json()
            msg_type = msg.get("type", "frame")

            if msg_type == "reset":
                fps = float(msg.get("fps") or TRAINING_FPS)
                analyzer.reset(fps=fps)
                frame_idx = 0
                await websocket.send_json({"type": "reset_ok", "fps": fps})
                continue

            if msg_type == "stop":
                summary = analyzer.finalize_session()
                if summary.total_reps > 0 and not save_started:
                    save_started = True
                    saved_session = await asyncio.to_thread(
                        _persist_session,
                        user["id"],
                        "webcam",
                        summary,
                        db_path,
                    )
                await websocket.send_json(
                    {
                        "type": "session_complete",
                        "saved": saved_session is not None,
                        "summary": saved_session or {
                            "total_reps": 0,
                            "fsm_valid_reps": 0,
                            "duration_seconds": summary.duration_seconds,
                            "disclaimer": RESEARCH_DISCLAIMER,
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

            payload: Dict[str, Any] = {
                "type": "frame_result",
                "frame_index": analysis.frame_index,
                "phase": analysis.phase,
                "rep_count": analysis.rep_count,
                "knee_angle": analysis.primary_angle_deg,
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
                "disclaimer": RESEARCH_DISCLAIMER,
            }
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        if not save_started and saved_session is None:
            summary = analyzer.finalize_session()
            if summary.total_reps > 0:
                save_started = True
                await asyncio.to_thread(
                    _persist_session,
                    user["id"],
                    "webcam",
                    summary,
                    db_path,
                    "Auto-saved on disconnect",
                )
