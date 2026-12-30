"""Regression tests for end-to-end audit fixes (Batch A + Batch B)."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np

from backend.analyzers.geometry import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
)
from backend.analyzers.lunges import LungeAnalyzer
from backend.analyzers.pushups import PushupAnalyzer
from backend.analyzers.rep_features import RepFeatureBuffer
from backend.analyzers.squat import SquatAnalyzer
from backend.analyzers.surya_namaskar import (
    LEFT_ELBOW,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_WRIST,
)
from backend.database import add_workout_rep, create_workout_session, open_db
from backend.main import create_app


def _make_blank(vis: float = 0.95) -> np.ndarray:
    lm = np.zeros((33, 5), dtype=np.float32)
    lm[:, 3] = vis
    lm[:, 4] = vis
    return lm


def _make_squat_frame(knee_deg: float, lower_vis: float = 0.95) -> np.ndarray:
    lm = _make_blank(vis=0.95)
    for idx in (LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE):
        lm[idx, 3] = lower_vis
    lm[LEFT_SHOULDER, :3] = (0.42, 0.20, 0.0)
    lm[RIGHT_SHOULDER, :3] = (0.58, 0.20, 0.0)
    lm[LEFT_HIP, :3] = (0.44, 0.45, 0.0)
    lm[RIGHT_HIP, :3] = (0.56, 0.45, 0.0)

    # Set knee position to yield exact 2D knee interior angle = knee_deg
    rad = math.radians(knee_deg)
    hip_l = (0.44, 0.45)
    knee_l = (0.44, 0.65)
    ank_l = (knee_l[0] + 0.20 * math.sin(math.pi - rad), knee_l[1] - 0.20 * math.cos(math.pi - rad))
    lm[LEFT_KNEE, :3] = (knee_l[0], knee_l[1], 0.0)
    lm[LEFT_ANKLE, :3] = (ank_l[0], ank_l[1], 0.0)

    hip_r = (0.56, 0.45)
    knee_r = (0.56, 0.65)
    ank_r = (knee_r[0] + 0.20 * math.sin(math.pi - rad), knee_r[1] - 0.20 * math.cos(math.pi - rad))
    lm[RIGHT_KNEE, :3] = (knee_r[0], knee_r[1], 0.0)
    lm[RIGHT_ANKLE, :3] = (ank_r[0], ank_r[1], 0.0)
    return lm


def test_rep_feature_buffer_calibration_is_bounded() -> None:
    buf = RepFeatureBuffer(fps=15.0)
    frame = _make_squat_frame(170.0)
    for _ in range(300):
        buf.push_calibration_frame(frame)
    assert len(buf._calibration_frames) == buf.max_calibration_frames
    assert len(buf._calibration_detected) == buf.max_calibration_frames

    buf.reset(clear_calibration=True)
    assert len(buf._calibration_frames) == 0
    assert len(buf._calibration_detected) == 0


def test_squat_fsm_visibility_guard_blocks_hallucinated_reps() -> None:
    az = SquatAnalyzer(ml_service=None, smoothing_alpha=1.0, min_rep_duration=0.4)
    az.reset(fps=10.0)
    # Full squat angle cycle with very low lower-body visibility (0.16 like live DB rep #1)
    angles = [170, 150, 120, 90, 85, 110, 145, 170]
    for i, ang in enumerate(angles):
        res = az.process_landmarks(_make_squat_frame(ang, lower_vis=0.16), i, i * 0.1)
        assert "Lower body out of frame" in res.cues[0]
    summary = az.finalize_session()
    assert summary.total_reps == 0


def _pt(origin: tuple[float, float], length: float, angle_deg: float) -> tuple[float, float]:
    r = math.radians(angle_deg)
    return (origin[0] + length * math.cos(r), origin[1] + length * math.sin(r))


def _make_lunge_narrow_or_wide(front_knee_deg: float, ankle_x_spread: float, flip_side: bool = False) -> np.ndarray:
    lm = _make_blank()
    lm[LEFT_SHOULDER, :3] = (0.50, 0.25, 0.0)
    lm[RIGHT_SHOULDER, :3] = (0.50, 0.25, 0.05)
    lm[LEFT_HIP, :3] = (0.50, 0.50, 0.0)
    lm[RIGHT_HIP, :3] = (0.50, 0.50, 0.05)

    hip = (0.50, 0.50)
    flex = max(0.0, min(1.0, (180.0 - front_knee_deg) / 90.0))
    knee = (0.50 + 0.02 + 0.08 * flex, 0.69 - 0.06 * flex)
    vh = np.array([hip[0] - knee[0], hip[1] - knee[1]], dtype=np.float64)
    base_ang = math.degrees(math.atan2(vh[1], vh[0]))
    ank = _pt(knee, 0.20, base_ang + front_knee_deg)

    # Opposite leg stays slightly less bent unless flip_side=True
    opp_deg = front_knee_deg - 15.0 if flip_side else min(175.0, front_knee_deg + 30.0)
    opp_knee = (0.50 - 0.02, 0.69)
    voh = np.array([hip[0] - opp_knee[0], hip[1] - opp_knee[1]], dtype=np.float64)
    obase = math.degrees(math.atan2(voh[1], voh[0]))
    opp_ank = _pt(opp_knee, 0.20, obase + opp_deg)

    # Force exact horizontal ankle spread
    ank_x = 0.50 + ankle_x_spread * 0.5
    opp_ank_x = 0.50 - ankle_x_spread * 0.5
    lm[LEFT_KNEE, :3] = (knee[0], knee[1], 0.0)
    lm[LEFT_ANKLE, :3] = (ank_x, ank[1], 0.0)
    lm[RIGHT_KNEE, :3] = (opp_knee[0], opp_knee[1], 0.05)
    lm[RIGHT_ANKLE, :3] = (opp_ank_x, opp_ank[1], 0.05)
    return lm


def test_lunge_bilateral_warning_and_side_lock() -> None:
    az = LungeAnalyzer(smoothing_alpha=1.0, min_rep_duration=0.4)
    az.reset(fps=10.0)

    # Narrow stance (ankle_x_spread = 0.04 => ratio << 0.35) + mid-rep opposite bend flip attempt
    seq = [
        (170, False),
        (140, False),
        (115, True),  # flip_side attempts to jump right knee lower
        (92, True),
        (120, True),
        (150, False),
        (170, False),
    ]
    sides_during_rep = []
    for i, (ang, flip) in enumerate(seq):
        res = az.process_landmarks(_make_lunge_narrow_or_wide(ang, ankle_x_spread=0.04, flip_side=flip), i, i * 0.1)
        if res.phase != "STANDING":
            sides_during_rep.append(res.metrics["front_side"])

    summary = az.finalize_session()
    assert summary.total_reps == 1
    assert any("split lunge" in w.lower() for w in summary.reps[0].warnings)
    # Front side remained locked throughout active rep
    assert len(set(sides_during_rep)) == 1


def test_pushup_front_view_warning_and_side_lock() -> None:
    def _head_on_pushup(elbow_deg: float, r_vis: float = 0.90) -> np.ndarray:
        lm = _make_blank(vis=0.90)
        # Head-on: shoulder.x == ankle.x (abs(dx) < 0.08)
        sh = (0.50, 0.45)
        el = (0.45, 0.56)
        vs = np.array([sh[0] - el[0], sh[1] - el[1]], dtype=np.float64)
        base_ang = math.degrees(math.atan2(vs[1], vs[0]))
        wr = _pt(el, 0.14, base_ang + elbow_deg)
        for idx in (LEFT_SHOULDER, RIGHT_SHOULDER):
            lm[idx, :3] = (sh[0], sh[1], 0.0)
            lm[idx, 3] = 0.95 if idx == LEFT_SHOULDER else r_vis
        for idx in (LEFT_ELBOW, RIGHT_ELBOW):
            lm[idx, :3] = (el[0], el[1], 0.0)
            lm[idx, 3] = 0.95 if idx == LEFT_ELBOW else r_vis
        for idx in (LEFT_WRIST, RIGHT_WRIST):
            lm[idx, :3] = (wr[0], wr[1], 0.0)
            lm[idx, 3] = 0.95 if idx == LEFT_WRIST else r_vis
        for idx in (LEFT_HIP, RIGHT_HIP):
            lm[idx, :3] = (0.50, 0.52, 0.0)
        for idx in (LEFT_ANKLE, RIGHT_ANKLE):
            lm[idx, :3] = (0.51, 0.62, 0.0)
        return lm

    az = PushupAnalyzer(smoothing_alpha=1.0, min_rep_duration=0.4)
    az.reset(fps=10.0)
    angles = [(170, 0.5), (135, 1.0), (110, 1.0), (92, 1.0), (115, 1.0), (140, 1.0), (170, 0.5)]
    active_sides = []
    for i, (ang, rv) in enumerate(angles):
        res = az.process_landmarks(_head_on_pushup(ang, r_vis=rv), i, i * 0.1)
        if res.phase != "PLANK_UP":
            active_sides.append(res.metrics["active_side"])
    summary = az.finalize_session()
    assert summary.total_reps == 1
    assert any("turn sideways" in w.lower() for w in summary.reps[0].warnings)
    assert len(set(active_sides)) == 1


def test_recommendations_isolate_squat_warnings_and_are_idempotent(tmp_path: Path) -> None:
    db_file = tmp_path / "rec_iso.db"
    app = create_app()
    app.state.db_path = str(db_file)

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"email": "iso@example.com", "password": "StrongPassword123!"},
        )
        assert reg.status_code == 201
        uid = reg.json()["user"]["id"]

        # Seed a Surya session with warnings (should NOT trigger squat form recommendations)
        sid = create_workout_session(
            user_id=uid,
            exercise_name="surya_namaskar",
            source_type="webcam",
            capture_fps=10.0,
            model_key="geometric_rule_verifier",
            db_path=str(db_file),
        )
        add_workout_rep(
            session_id=sid,
            rep_number=1,
            depth_quality="Pranamasana",
            duration_seconds=1.0,
            fsm_warnings=["Hold palms near heart center."],
            ml_status="unavailable",
            db_path=str(db_file),
        )

        r1 = client.get("/api/recommendations")
        assert r1.status_code == 200
        recs1 = r1.json()["recommendations"]
        assert all("palms" not in r["title"].lower() for r in recs1)
        ids1 = [r["id"] for r in recs1]

        # Second GET must be idempotent (same row IDs, no delete+reinsert churn)
        r2 = client.get("/api/recommendations")
        assert r2.status_code == 200
        ids2 = [r["id"] for r in r2.json()["recommendations"]]
        assert ids1 == ids2


def test_live_session_started_at_reflects_duration(tmp_path: Path) -> None:
    from backend.routers.exercises import _persist_exercise_session
    from backend.analyzers.base import SessionSummary

    db_file = tmp_path / "ts_test.db"
    app = create_app()
    app.state.db_path = str(db_file)

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"email": "ts@example.com", "password": "StrongPassword123!"},
        )
        uid = reg.json()["user"]["id"]
        summary = SessionSummary(
            exercise_name="lunges",
            total_reps=0,
            valid_reps=0,
            duration_seconds=30.0,
            capture_fps=9.5,
            reps=[],
            metadata={"frames_seen": 285, "frames_detected": 285},
        )
        res = _persist_exercise_session(uid, "webcam", summary, str(db_file))
        with open_db(str(db_file)) as conn:
            row = conn.execute(
                "SELECT started_at, ended_at FROM workout_sessions WHERE id = ?",
                (res["session_id"],),
            ).fetchone()
        s_dt = datetime.strptime(row["started_at"], "%Y-%m-%d %H:%M:%S")
        e_dt = datetime.strptime(row["ended_at"], "%Y-%m-%d %H:%M:%S")
        assert abs((e_dt - s_dt).total_seconds() - 30.0) <= 1.0
