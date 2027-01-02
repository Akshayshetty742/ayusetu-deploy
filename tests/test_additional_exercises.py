"""Phase 9 unit & API tests for rule-based Lunges and Push-ups analyzers."""

from __future__ import annotations

import base64
import math
from pathlib import Path
import tempfile

import cv2
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
import numpy as np
import pytest

from backend.analyzers.base import get_analyzer_registry
from backend.analyzers.bicep_curls import BicepCurlAnalyzer
from backend.analyzers.geometry import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from backend.analyzers.jumping_jacks import JumpingJackAnalyzer
from backend.analyzers.lunges import EXERCISE_DISCLAIMER, LungeAnalyzer
from backend.analyzers.plank import PlankAnalyzer
from backend.analyzers.pushups import PushupAnalyzer
from backend.main import create_app


def _blank_landmarks(vis: float = 0.95) -> np.ndarray:
    lm = np.zeros((33, 5), dtype=np.float32)
    lm[:, 3] = vis
    lm[:, 4] = vis
    return lm


def _point_at_angle(origin: tuple[float, float], length: float, angle_deg: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    return (origin[0] + length * math.cos(rad), origin[1] + length * math.sin(rad))


def _make_lunge_frame(front_knee_deg: float, torso_lean_deg: float = 0.0) -> np.ndarray:
    """Side-view synthetic lunge with controllable front knee interior angle & torso lean.

    Coordinate frame: x right, y down.
    """
    lm = _blank_landmarks()
    hip = (0.50, 0.50)
    # Torso leans forward (+x) by torso_lean_deg relative to upward vertical (-y)
    rad = math.radians(torso_lean_deg)
    sh = (hip[0] + 0.22 * math.sin(rad), hip[1] - 0.22 * math.cos(rad))
    lm[LEFT_SHOULDER, :3] = (sh[0], sh[1], 0.0)
    lm[RIGHT_SHOULDER, :3] = (sh[0], sh[1], 0.05)
    lm[LEFT_HIP, :3] = (hip[0], hip[1], 0.0)
    lm[RIGHT_HIP, :3] = (hip[0], hip[1], 0.05)

    # Front leg (left): thigh bends forward-down as knee flexes
    flex_frac = max(0.0, min(1.0, (180.0 - front_knee_deg) / 90.0))
    knee_x = hip[0] + 0.04 + 0.16 * flex_frac
    knee_y = hip[1] + 0.19 - 0.15 * flex_frac
    knee = (knee_x, knee_y)

    # Compute ankle placed so interior angle(hip, knee, ankle) == front_knee_deg
    vh = np.array([hip[0] - knee[0], hip[1] - knee[1]], dtype=np.float64)
    base_ang = math.degrees(math.atan2(vh[1], vh[0]))
    ankle = _point_at_angle(knee, 0.20, base_ang + front_knee_deg)

    lm[LEFT_KNEE, :3] = (knee[0], knee[1], 0.0)
    lm[LEFT_ANKLE, :3] = (ankle[0], ankle[1], 0.0)

    # Back leg (right): straighter / trailing behind
    r_knee = (hip[0] - 0.06 * flex_frac, hip[1] + 0.20)
    r_ankle = (r_knee[0] - 0.16 * flex_frac, r_knee[1] + 0.16)
    lm[RIGHT_KNEE, :3] = (r_knee[0], r_knee[1], 0.05)
    lm[RIGHT_ANKLE, :3] = (r_ankle[0], r_ankle[1], 0.05)
    return lm


def _make_pushup_frame(elbow_deg: float, hip_y_offset: float = 0.0) -> np.ndarray:
    """Side-view synthetic push-up with controllable elbow interior angle & hip y-offset.

    In image coords (y increases downward):
    - hip_y_offset > 0 => hip drops below line (hip_sag)
    - hip_y_offset < 0 => hip rises above line (hip_pike)
    """
    lm = _blank_landmarks()
    shoulder = (0.35, 0.45)
    ankle = (0.85, 0.55)
    hip = (0.60, 0.50 + hip_y_offset)

    # Upper arm points slightly down-back to elbow; forearm positioned to yield elbow_deg
    elbow = (0.30, 0.57)
    vs = np.array([shoulder[0] - elbow[0], shoulder[1] - elbow[1]], dtype=np.float64)
    base_ang = math.degrees(math.atan2(vs[1], vs[0]))
    wrist = _point_at_angle(elbow, 0.14, base_ang + elbow_deg)

    for idx in (LEFT_SHOULDER, RIGHT_SHOULDER):
        lm[idx, :3] = (shoulder[0], shoulder[1], 0.0 if idx == LEFT_SHOULDER else 0.05)
    for idx in (LEFT_ELBOW, RIGHT_ELBOW):
        lm[idx, :3] = (elbow[0], elbow[1], 0.0 if idx == LEFT_ELBOW else 0.05)
    for idx in (LEFT_WRIST, RIGHT_WRIST):
        lm[idx, :3] = (wrist[0], wrist[1], 0.0 if idx == LEFT_WRIST else 0.05)
    for idx in (LEFT_HIP, RIGHT_HIP):
        lm[idx, :3] = (hip[0], hip[1], 0.0 if idx == LEFT_HIP else 0.05)
    for idx in (LEFT_ANKLE, RIGHT_ANKLE):
        lm[idx, :3] = (ankle[0], ankle[1], 0.0 if idx == LEFT_ANKLE else 0.05)
    return lm


def test_registry_contains_all_rule_exercises() -> None:
    reg = get_analyzer_registry()
    for key in ("pushups", "bicep_curls", "lunges", "plank", "jumping_jacks"):
        assert key in reg
        assert reg[key].uses_sequence_pipeline is False
        assert reg[key]().exercise_key == key


def _make_bicep_curl_frame(elbow_deg: float, shoulder_swing_deg: float = 10.0) -> np.ndarray:
    """Front/side synthetic bicep curl with controllable elbow angle & hip-shoulder-elbow swing."""
    lm = _blank_landmarks()
    sh = (0.45, 0.30)
    hip = (0.45, 0.58)
    # Upper arm angles forward/outward from downward vertical (+y) by shoulder_swing_deg
    sw_rad = math.radians(shoulder_swing_deg)
    el = (sh[0] + 0.16 * math.sin(sw_rad), sh[1] + 0.16 * math.cos(sw_rad))
    vs = np.array([sh[0] - el[0], sh[1] - el[1]], dtype=np.float64)
    base_ang = math.degrees(math.atan2(vs[1], vs[0]))
    wr = _point_at_angle(el, 0.15, base_ang + elbow_deg)

    for idx in (LEFT_SHOULDER, RIGHT_SHOULDER):
        lm[idx, :3] = (sh[0], sh[1], 0.0 if idx == LEFT_SHOULDER else 0.05)
    for idx in (LEFT_HIP, RIGHT_HIP):
        lm[idx, :3] = (hip[0], hip[1], 0.0 if idx == LEFT_HIP else 0.05)
    for idx in (LEFT_ELBOW, RIGHT_ELBOW):
        lm[idx, :3] = (el[0], el[1], 0.0 if idx == LEFT_ELBOW else 0.05)
    for idx in (LEFT_WRIST, RIGHT_WRIST):
        lm[idx, :3] = (wr[0], wr[1], 0.0 if idx == LEFT_WRIST else 0.05)
    return lm


def _make_plank_frame(hip_y_offset: float = 0.0, vertical: bool = False) -> np.ndarray:
    """Side-view synthetic horizontal plank frame."""
    lm = _blank_landmarks()
    if vertical:
        sh, hip, ank = (0.50, 0.25), (0.50, 0.55), (0.50, 0.85)
    else:
        sh, hip, ank = (0.25, 0.50), (0.52, 0.50 + hip_y_offset), (0.80, 0.50)
    for idx in (LEFT_SHOULDER, RIGHT_SHOULDER):
        lm[idx, :3] = (sh[0], sh[1], 0.0 if idx == LEFT_SHOULDER else 0.05)
    for idx in (LEFT_HIP, RIGHT_HIP):
        lm[idx, :3] = (hip[0], hip[1], 0.0 if idx == LEFT_HIP else 0.05)
    for idx in (LEFT_ANKLE, RIGHT_ANKLE):
        lm[idx, :3] = (ank[0], ank[1], 0.0 if idx == LEFT_ANKLE else 0.05)
    return lm


def _make_jumping_jack_frame(open_pose: bool, hands_up: bool | None = None, feet_wide: bool | None = None) -> np.ndarray:
    """Front-view synthetic jumping jack frame."""
    h_up = open_pose if hands_up is None else hands_up
    f_wide = open_pose if feet_wide is None else feet_wide
    lm = _blank_landmarks()
    lm[NOSE, :3] = (0.50, 0.16, 0.0)
    lm[LEFT_SHOULDER, :3] = (0.42, 0.28, 0.0)
    lm[RIGHT_SHOULDER, :3] = (0.58, 0.28, 0.0)
    lm[LEFT_HIP, :3] = (0.44, 0.52, 0.0)
    lm[RIGHT_HIP, :3] = (0.56, 0.52, 0.0)
    if h_up:
        lm[LEFT_WRIST, :3] = (0.35, 0.08, 0.0)
        lm[RIGHT_WRIST, :3] = (0.65, 0.08, 0.0)
    else:
        lm[LEFT_WRIST, :3] = (0.38, 0.56, 0.0)
        lm[RIGHT_WRIST, :3] = (0.62, 0.56, 0.0)
    if f_wide:
        # shoulder_width = 0.16; wide spread = 0.30 (1.88x)
        lm[LEFT_ANKLE, :3] = (0.35, 0.88, 0.0)
        lm[RIGHT_ANKLE, :3] = (0.65, 0.88, 0.0)
    else:
        # closed spread = 0.10 (0.62x)
        lm[LEFT_ANKLE, :3] = (0.45, 0.88, 0.0)
        lm[RIGHT_ANKLE, :3] = (0.55, 0.88, 0.0)
    return lm


def test_bicep_curl_full_rep_and_elbow_drift_warning() -> None:
    az = BicepCurlAnalyzer(smoothing_alpha=1.0, min_rep_duration=0.35)
    az.reset(fps=10.0)
    angles = [165, 150, 130, 100, 70, 52, 65, 105, 138, 155, 165]
    for i, ang in enumerate(angles):
        az.process_landmarks(_make_bicep_curl_frame(ang, shoulder_swing_deg=12.0), i, i * 0.1)

    clean = az.finalize_session()
    assert clean.total_reps == 1
    assert clean.valid_reps == 1
    assert clean.reps[0].depth_quality == "Full Curl"
    assert clean.reps[0].warnings == []

    # Rep with excessive shoulder swing (hip-shoulder-elbow > 35 deg)
    az.reset(fps=10.0)
    for i, ang in enumerate(angles):
        az.process_landmarks(_make_bicep_curl_frame(ang, shoulder_swing_deg=48.0), i, i * 0.1)
    swing = az.finalize_session()
    assert swing.total_reps == 1
    assert any("shoulder swing" in w.lower() for w in swing.reps[0].warnings)


def test_plank_hold_timer_and_sag_pike_pause() -> None:
    az = PlankAnalyzer(smoothing_alpha=1.0, min_segment_seconds=0.5)
    az.reset(fps=10.0)

    ts = 0.0
    # 1.5s good plank hold (16 frames at 0.1s)
    for i in range(16):
        res = az.process_landmarks(_make_plank_frame(hip_y_offset=0.0), i, ts)
        ts += 0.1
    assert res.phase == "HOLDING"
    assert abs(res.metrics["hold_seconds"] - 1.5) < 0.05

    # Hip sag pauses timer & emits warning
    sag_res = az.process_landmarks(_make_plank_frame(hip_y_offset=0.10), 16, ts)
    ts += 0.1
    assert sag_res.phase == "PAUSED"
    assert sag_res.metrics["timer_running"] is False
    assert sag_res.metrics["alignment_status"] == "hip_sag"
    hold_after_sag = sag_res.metrics["hold_seconds"]

    # Another sag frame must NOT advance timer
    sag_res2 = az.process_landmarks(_make_plank_frame(hip_y_offset=0.10), 17, ts)
    ts += 0.1
    assert sag_res2.metrics["hold_seconds"] == hold_after_sag

    # Hip pike also pauses and warns
    pike_res = az.process_landmarks(_make_plank_frame(hip_y_offset=-0.10), 18, ts)
    ts += 0.1
    assert pike_res.phase == "PAUSED"
    assert pike_res.metrics["alignment_status"] == "hip_pike"

    # Non-horizontal standing pose must not run timer
    vert_res = az.process_landmarks(_make_plank_frame(vertical=True), 19, ts)
    assert vert_res.metrics["timer_running"] is False

    summary = az.finalize_session()
    assert summary.metadata["is_hold_exercise"] is True
    assert abs(summary.metadata["hold_seconds"] - 1.5) < 0.05
    assert summary.total_reps == 1


def test_jumping_jack_rep_count_and_partial_cues() -> None:
    az = JumpingJackAnalyzer(smoothing_alpha=1.0, min_rep_duration=0.3)
    az.reset(fps=10.0)

    seq = [
        _make_jumping_jack_frame(False),
        _make_jumping_jack_frame(False),
        _make_jumping_jack_frame(True),
        _make_jumping_jack_frame(True),
        _make_jumping_jack_frame(True),
        _make_jumping_jack_frame(False),
        _make_jumping_jack_frame(False),
        # Rep 2
        _make_jumping_jack_frame(True),
        _make_jumping_jack_frame(True),
        _make_jumping_jack_frame(True),
        _make_jumping_jack_frame(False),
    ]
    for i, lm in enumerate(seq):
        az.process_landmarks(lm, i, i * 0.15)

    summary = az.finalize_session()
    assert summary.total_reps == 2
    assert summary.valid_reps == 2
    assert summary.reps[0].depth_quality == "Full Jack"

    # Half-pose (hands up, feet still closed) should NOT transition to OPEN or count rep
    az.reset(fps=10.0)
    half = _make_jumping_jack_frame(False, hands_up=True, feet_wide=False)
    res_half = az.process_landmarks(half, 0, 0.0)
    assert res_half.phase == "CLOSED"
    assert any("feet wider" in c.lower() for c in res_half.cues)
    assert az.finalize_session().total_reps == 0


def test_lunge_full_rep_and_torso_lean_warning() -> None:
    analyzer = LungeAnalyzer(smoothing_alpha=1.0, min_rep_duration=0.4)
    analyzer.reset(fps=10.0)

    # Good upright deep lunge rep: 170 -> 88 -> 170
    angles = [170, 165, 145, 125, 105, 88, 92, 115, 140, 162, 170]
    for i, ang in enumerate(angles):
        analyzer.process_landmarks(_make_lunge_frame(ang, torso_lean_deg=8.0), i, i * 0.1)

    summary = analyzer.finalize_session()
    assert summary.total_reps == 1
    assert summary.valid_reps == 1
    assert summary.reps[0].depth_quality in {"Deep", "Target Depth"}
    assert "Keep torso upright" not in summary.reps[0].warnings
    assert summary.reps[0].ml_result["model_key"] == "geometric_rule_verifier"
    assert summary.reps[0].ml_result["status"] == "unavailable"
    assert summary.metadata["disclaimer"] == EXERCISE_DISCLAIMER

    # Shallow lunge with excessive forward torso lean
    analyzer.reset(fps=10.0)
    shallow_angles = [170, 150, 130, 118, 122, 138, 160, 170]
    for i, ang in enumerate(shallow_angles):
        analyzer.process_landmarks(_make_lunge_frame(ang, torso_lean_deg=38.0), i, i * 0.1)

    summary2 = analyzer.finalize_session()
    assert summary2.total_reps == 1
    assert summary2.valid_reps == 0
    assert summary2.reps[0].depth_quality == "Shallow"
    assert "Keep torso upright" in summary2.reps[0].warnings


def test_pushup_full_rep_sag_and_pike_warnings() -> None:
    # Clean full-depth push-up
    analyzer = PushupAnalyzer(smoothing_alpha=1.0, min_rep_duration=0.4)
    analyzer.reset(fps=10.0)
    angles = [170, 155, 135, 115, 90, 95, 120, 145, 165, 170]
    for i, ang in enumerate(angles):
        analyzer.process_landmarks(_make_pushup_frame(ang, hip_y_offset=0.0), i, i * 0.1)

    clean = analyzer.finalize_session()
    assert clean.total_reps == 1
    assert clean.valid_reps == 1
    assert clean.reps[0].depth_quality == "Full Depth"
    assert clean.reps[0].warnings == []
    assert clean.reps[0].ml_result["model_key"] == "geometric_rule_verifier"

    # Push-up with hip sag (hip_y_offset > 0)
    analyzer.reset(fps=10.0)
    for i, ang in enumerate(angles):
        analyzer.process_landmarks(_make_pushup_frame(ang, hip_y_offset=0.10), i, i * 0.1)
    sag = analyzer.finalize_session()
    assert sag.total_reps == 1
    assert "Engage core — hips sagging" in sag.reps[0].warnings

    # Push-up with hip pike (hip_y_offset < 0)
    analyzer.reset(fps=10.0)
    for i, ang in enumerate(angles):
        analyzer.process_landmarks(_make_pushup_frame(ang, hip_y_offset=-0.10), i, i * 0.1)
    pike = analyzer.finalize_session()
    assert pike.total_reps == 1
    assert "Lower hips into a straight line" in pike.reps[0].warnings


def test_rule_exercise_endpoints_and_temp_cleanup(tmp_path: Path) -> None:
    db_file = tmp_path / "test_phase9.db"

    class _FakePoseService:
        def __init__(self) -> None:
            self.seq = [_make_pushup_frame(170.0), _make_pushup_frame(90.0), _make_pushup_frame(170.0)]
            self.idx = 0

        def detect_bgr(self, _frame):
            lm = self.seq[self.idx % len(self.seq)]
            self.idx += 1
            return lm

        def detect_image_bytes(self, _raw: bytes):
            lm = _make_lunge_frame(165.0)
            return lm

    app = create_app()
    app.state.db_path = str(db_file)
    app.state.pose_service = _FakePoseService()

    with TestClient(app) as client:
        # Unauthenticated rejection
        assert client.get("/api/analyze/exercise/list").status_code == 401
        assert client.post(
            "/api/analyze/exercise/lunges/upload",
            files={"file": ("clip.mp4", b"fake", "video/mp4")},
        ).status_code == 401

        # Unauthenticated WebSocket rejected with 4401
        with pytest.raises(WebSocketDisconnect) as exc_auth:
            with client.websocket_connect("/api/analyze/exercise/lunges/live"):
                pass
        assert exc_auth.value.code == 4401

        # Register & authenticate
        reg = client.post(
            "/api/auth/register",
            json={
                "email": "phase9@example.com",
                "password": "StrongPassword123!",
                "full_name": "Phase Nine Tester",
            },
        )
        assert reg.status_code == 201

        # List endpoint
        listing = client.get("/api/analyze/exercise/list")
        assert listing.status_code == 200
        keys = {e["exercise_key"] for e in listing.json()["exercises"]}
        assert keys == {"pushups", "bicep_curls", "lunges", "plank", "jumping_jacks"}
        assert listing.json()["disclaimer"] == EXERCISE_DISCLAIMER

        # Unsupported exercise 404
        assert (
            client.post(
                "/api/analyze/exercise/burpees/upload",
                files={"file": ("clip.mp4", b"fake", "video/mp4")},
            ).status_code
            == 404
        )
        with pytest.raises(WebSocketDisconnect) as exc_404:
            with client.websocket_connect("/api/analyze/exercise/burpees/live"):
                pass
        assert exc_404.value.code == 4404

        # Bad extension rejected
        bad_ext = client.post(
            "/api/analyze/exercise/pushups/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 400

        # Valid tiny MP4 upload & temp-file cleanup check
        tmp_dir = Path(tempfile.gettempdir())
        before_tmp = {
            p.name
            for p in tmp_dir.iterdir()
            if p.name.startswith("ayusetu_lunges_") or p.name.startswith("ayusetu_pushups_")
        }

        vid_path = tmp_path / "tiny.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (64, 64))
        for _ in range(5):
            writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
        writer.release()

        for ex in ("pushups", "bicep_curls", "lunges", "plank", "jumping_jacks"):
            resp = client.post(
                f"/api/analyze/exercise/{ex}/upload",
                files={"file": ("tiny.mp4", vid_path.read_bytes(), "video/mp4")},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["exercise_name"] == ex
            assert body["verifier_type"] == "geometric_rule_based_not_ml"
            assert body["disclaimer"] == EXERCISE_DISCLAIMER
            assert body["frames_seen"] == 5

        after_tmp = {
            p.name
            for p in tmp_dir.iterdir()
            if p.name.startswith("ayusetu_lunges_") or p.name.startswith("ayusetu_pushups_")
        }
        assert after_tmp == before_tmp

        # Authenticated WebSocket smoke test for all 5 rule-based exercises
        fake_b64 = base64.b64encode(b"jpeg-placeholder").decode("ascii")
        for ex in ("pushups", "bicep_curls", "lunges", "plank", "jumping_jacks"):
            with client.websocket_connect(f"/api/analyze/exercise/{ex}/live") as ws:
                ws.send_json({"type": "frame", "data": fake_b64, "timestamp_s": 0.1})
                frame_msg = ws.receive_json()
                assert frame_msg["type"] == "frame_result"
                assert frame_msg["disclaimer"] == EXERCISE_DISCLAIMER
                assert "phase" in frame_msg

                ws.send_json({"type": "stop"})
                done = ws.receive_json()
                assert done["type"] == "session_complete"
