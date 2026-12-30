"""Phase 8 Surya Namaskar endpoints (geometric pose verifier — NOT ML classifier)."""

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

from backend.analyzers.surya_namaskar import (
    SURYA_DISCLAIMER,
    SURYA_SEQUENCE,
    SuryaNamaskarAnalyzer,
)
from backend.auth import validate_session
from backend.config import SESSION_COOKIE_NAME
from backend.database import add_workout_rep, create_workout_session, open_db
from backend.deps import get_current_user, get_db_path, get_pose_service

router = APIRouter(prefix="/api/analyze/surya", tags=["surya_namaskar"])

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 1024 * 1024


def _persist_surya_session(
    user_id: int,
    source_type: str,
    summary,
    db_path: Optional[str],
    notes: str = "",
) -> Dict[str, Any]:
    sid = create_workout_session(
        user_id=user_id,
        exercise_name="surya_namaskar",
        source_type=source_type,
        capture_fps=summary.capture_fps,
        model_key="geometric_rule_verifier",
        model_version="surya_geom_v1",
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
                int(summary.total_reps),  # completed rounds
                int(summary.valid_reps),  # verified pose steps
                sid,
            ),
        )
        conn.commit()

    steps_out: List[Dict[str, Any]] = []
    for step_rec in summary.reps:
        avg_conf = step_rec.extra.get("avg_pose_confidence")
        add_workout_rep(
            session_id=sid,
            rep_number=step_rec.rep_number,
            start_frame=step_rec.start_frame,
            inflection_frame=step_rec.inflection_frame,
            end_frame=step_rec.end_frame,
            min_knee_angle=step_rec.min_primary_angle,
            depth_quality=step_rec.depth_quality,
            duration_seconds=step_rec.duration_seconds,
            fsm_warnings=step_rec.warnings,
            ml_status="unavailable",
            ml_reason="Geometric rule-based verifier (not a trained ML classifier).",
            ml_model_key="geometric_rule_verifier",
            db_path=db_path,
        )
        steps_out.append(
            {
                "sequence_index": step_rec.rep_number,
                "pose_step": step_rec.extra.get("pose_step"),
                "pose_key": step_rec.extra.get("pose_key"),
                "sanskrit_name": step_rec.depth_quality,
                "english_name": step_rec.extra.get("english_name"),
                "round_number": step_rec.extra.get("round_number"),
                "hold_seconds": step_rec.duration_seconds,
                "avg_confidence": avg_conf,
                "alignment_warnings": step_rec.warnings,
            }
        )

    return {
        "session_id": sid,
        "exercise_name": "surya_namaskar",
        "verifier_type": "geometric_rule_based_not_ml",
        "source_type": source_type,
        "duration_seconds": summary.duration_seconds,
        "capture_fps": summary.capture_fps,
        "completed_rounds": summary.metadata.get("completed_rounds", summary.total_reps),
        "verified_pose_steps": summary.metadata.get("verified_pose_steps", len(steps_out)),
        "final_expected_step": summary.metadata.get("final_expected_step", 1),
        "frames_seen": summary.metadata.get("frames_seen", 0),
        "frames_detected": summary.metadata.get("frames_detected", 0),
        "verified_steps": steps_out,
        "disclaimer": SURYA_DISCLAIMER,
    }


@router.get("/poses")
def list_surya_poses(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    return {
        "verifier_type": "geometric_rule_based_not_ml",
        "poses": [p.to_dict() for p in SURYA_SEQUENCE],
        "disclaimer": SURYA_DISCLAIMER,
    }


@router.post("/upload")
async def analyze_surya_upload(
    request: Request,
    file: UploadFile = File(...),
    hold_seconds: float = Query(default=0.60, ge=0.1, le=5.0),
    notes: str = Query(default="", max_length=500),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video format '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )

    tmp_path: Optional[str] = None
    try:
        fd, tmp_path = tempfile.mkstemp(prefix="ayusetu_surya_", suffix=ext)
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
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        pose_service = get_pose_service(request)
        analyzer = SuryaNamaskarAnalyzer(hold_seconds=hold_seconds)
        try:
            summary = await asyncio.to_thread(analyzer.analyze_video_file, tmp_path, pose_service)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid or unreadable video: {exc}") from exc

        return await asyncio.to_thread(
            _persist_surya_session,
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
async def analyze_surya_live_ws(websocket: WebSocket) -> None:
    """WebSocket streaming webcam frames for ordered 12-pose Surya Namaskar verification."""
    token = websocket.cookies.get(SESSION_COOKIE_NAME)
    db_path = getattr(websocket.app.state, "db_path", None)
    user = validate_session(token or "", db_path=db_path)
    if user is None:
        await websocket.close(code=4401, reason="Authentication required")
        return

    await websocket.accept()

    try:
        hold_s = float(websocket.query_params.get("hold_seconds", "0.60"))
        hold_s = max(0.1, min(5.0, hold_s))
    except ValueError:
        hold_s = 0.60

    pose_service = getattr(websocket.app.state, "pose_service", None)
    if pose_service is None:
        from backend.services.pose_service import PoseLandmarkerService

        pose_service = PoseLandmarkerService()
        websocket.app.state.pose_service = pose_service

    analyzer = SuryaNamaskarAnalyzer(hold_seconds=hold_s)
    analyzer.reset(fps=10.0)
    frame_idx = 0
    saved_session: Optional[Dict[str, Any]] = None
    save_started = False

    try:
        while True:
            msg = await websocket.receive_json()
            msg_type = msg.get("type", "frame")

            if msg_type == "reset":
                analyzer.reset(fps=float(msg.get("fps") or 10.0))
                frame_idx = 0
                await websocket.send_json({"type": "reset_ok", "disclaimer": SURYA_DISCLAIMER})
                continue

            if msg_type == "stop":
                summary = analyzer.finalize_session()
                if (summary.valid_reps > 0 or summary.total_reps > 0) and not save_started:
                    save_started = True
                    saved_session = await asyncio.to_thread(
                        _persist_surya_session,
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
                            "completed_rounds": 0,
                            "verified_pose_steps": 0,
                            "duration_seconds": summary.duration_seconds,
                            "disclaimer": SURYA_DISCLAIMER,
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

            step_verified = None
            if analysis.completed_rep is not None:
                sr = analysis.completed_rep
                step_verified = {
                    "sequence_index": sr.rep_number,
                    "pose_step": sr.extra.get("pose_step"),
                    "pose_key": sr.extra.get("pose_key"),
                    "sanskrit_name": sr.depth_quality,
                    "english_name": sr.extra.get("english_name"),
                    "round_number": sr.extra.get("round_number"),
                    "avg_confidence": sr.extra.get("avg_pose_confidence"),
                }

            await websocket.send_json(
                {
                    "type": "frame_result",
                    "frame_index": analysis.frame_index,
                    "phase": analysis.phase,
                    "cues": analysis.cues,
                    "metrics": analysis.metrics,
                    "landmarks": (
                        [[round(float(v), 4) for v in row] for row in landmarks]
                        if landmarks is not None
                        else None
                    ),
                    "step_verified": step_verified,
                    "disclaimer": SURYA_DISCLAIMER,
                }
            )
    except WebSocketDisconnect:
        if not save_started and saved_session is None:
            summary = analyzer.finalize_session()
            if summary.valid_reps > 0 or summary.total_reps > 0:
                save_started = True
                await asyncio.to_thread(
                    _persist_surya_session,
                    user["id"],
                    "webcam",
                    summary,
                    db_path,
                    "Auto-saved on disconnect",
                )
