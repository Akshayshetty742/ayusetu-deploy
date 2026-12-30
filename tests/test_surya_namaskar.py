"""Phase 8 unit & API tests for Surya Namaskar 12-pose geometric verifier."""

import base64
import glob
import os
import tempfile

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from backend.analyzers.base import get_analyzer_registry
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
from backend.analyzers.surya_namaskar import (
    LEFT_ELBOW,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_WRIST,
    SURYA_DISCLAIMER,
    SURYA_SEQUENCE,
    SuryaNamaskarAnalyzer,
    extract_surya_features,
    score_all_poses,
)
from backend.main import create_app


def _make_lm(pts: dict[str, tuple[float, float]], vis: float = 0.95) -> np.ndarray:
    """Build synthetic (33, 5) landmark array from side-profile / front keypoints."""
    lm = np.zeros((33, 5), dtype=np.float32)
    lm[:, 3] = vis
    lm[:, 4] = vis

    def set_pair(li: int, ri: int, lxy: tuple[float, float], rxy: tuple[float, float] | None = None):
        rxy = lxy if rxy is None else rxy
        lm[li, :3] = [lxy[0], lxy[1], 0.0]
        lm[ri, :3] = [rxy[0], rxy[1], 0.0]

    set_pair(LEFT_SHOULDER, RIGHT_SHOULDER, pts["l_sh"], pts.get("r_sh"))
    set_pair(LEFT_ELBOW, RIGHT_ELBOW, pts["l_el"], pts.get("r_el"))
    set_pair(LEFT_WRIST, RIGHT_WRIST, pts["l_wr"], pts.get("r_wr"))
    set_pair(LEFT_HIP, RIGHT_HIP, pts["l_hip"], pts.get("r_hip"))
    set_pair(LEFT_KNEE, RIGHT_KNEE, pts["l_knee"], pts.get("r_knee"))
    set_pair(LEFT_ANKLE, RIGHT_ANKLE, pts["l_ank"], pts.get("r_ank"))
    return lm


def _pose_fixture(pose_key: str) -> np.ndarray:
    """Return anatomically consistent synthetic landmarks for each distinct Surya pose."""
    if pose_key == "pranamasana":
        # Upright, palms together at chest, legs straight
        return _make_lm({
            "l_sh": (0.44, 0.25), "r_sh": (0.56, 0.25),
            "l_el": (0.43, 0.36), "r_el": (0.57, 0.36),
            "l_wr": (0.49, 0.32), "r_wr": (0.51, 0.32),
            "l_hip": (0.46, 0.50), "r_hip": (0.54, 0.50),
            "l_knee": (0.46, 0.70), "r_knee": (0.54, 0.70),
            "l_ank": (0.46, 0.90), "r_ank": (0.54, 0.90),
        })
    if pose_key == "hastauttanasana":
        # Upright, arms extended straight overhead
        return _make_lm({
            "l_sh": (0.44, 0.30), "r_sh": (0.56, 0.30),
            "l_el": (0.44, 0.16), "r_el": (0.56, 0.16),
            "l_wr": (0.45, 0.04), "r_wr": (0.55, 0.04),
            "l_hip": (0.46, 0.54), "r_hip": (0.54, 0.54),
            "l_knee": (0.46, 0.72), "r_knee": (0.54, 0.72),
            "l_ank": (0.46, 0.90), "r_ank": (0.54, 0.90),
        })
    if pose_key == "hastapadasana":
        # Standing forward fold, hips above shoulders, straight knees, hands by feet
        return _make_lm({
            "l_sh": (0.54, 0.72),
            "l_el": (0.54, 0.81),
            "l_wr": (0.52, 0.89),
            "l_hip": (0.48, 0.50),
            "l_knee": (0.48, 0.70),
            "l_ank": (0.48, 0.90),
        })
    if pose_key == "ashwa_sanchalanasana":
        # Low lunge: wide ankle spread, bent front knee (~90 deg), torso angled upright
        return _make_lm({
            "l_sh": (0.45, 0.42),
            "l_el": (0.46, 0.58),
            "l_wr": (0.46, 0.78),
            "l_hip": (0.50, 0.62),
            "l_knee": (0.34, 0.62), "r_knee": (0.64, 0.78),
            "l_ank": (0.34, 0.82), "r_ank": (0.78, 0.82),
        })
    if pose_key == "dandasana":
        # Straight horizontal plank, straight elbows, straight knees
        return _make_lm({
            "l_sh": (0.28, 0.55),
            "l_el": (0.28, 0.69),
            "l_wr": (0.28, 0.82),
            "l_hip": (0.52, 0.57),
            "l_knee": (0.68, 0.58),
            "l_ank": (0.84, 0.59),
        })
    if pose_key == "ashtanga_namaskara":
        # Eight-limbed salute: elbows bent, knees bent, hips lifted above chest
        return _make_lm({
            "l_sh": (0.30, 0.74),
            "l_el": (0.38, 0.66),
            "l_wr": (0.32, 0.80),
            "l_hip": (0.52, 0.58),
            "l_knee": (0.62, 0.78),
            "l_ank": (0.78, 0.78),
        })
    if pose_key == "bhujangasana":
        # Cobra: chest lifted diagonal/upright, hips low, straight legs narrow stance
        return _make_lm({
            "l_sh": (0.32, 0.48),
            "l_el": (0.33, 0.66),
            "l_wr": (0.34, 0.82),
            "l_hip": (0.46, 0.78),
            "l_knee": (0.64, 0.80),
            "l_ank": (0.82, 0.81),
        })
    if pose_key == "adho_mukha_svanasana":
        # Downward Dog: inverted V, hips high, hands far from feet
        return _make_lm({
            "l_sh": (0.34, 0.64),
            "l_el": (0.26, 0.73),
            "l_wr": (0.18, 0.82),
            "l_hip": (0.52, 0.36),
            "l_knee": (0.64, 0.59),
            "l_ank": (0.76, 0.82),
        })
    raise ValueError(f"Unknown pose key: {pose_key}")


def test_registry_and_12_pose_sequence_definition():
    reg = get_analyzer_registry()
    assert "surya_namaskar" in reg
    inst = reg["surya_namaskar"]()
    assert inst.uses_sequence_pipeline is True
    assert len(SURYA_SEQUENCE) == 12
    assert [p.step for p in SURYA_SEQUENCE] == list(range(1, 13))
    assert SURYA_SEQUENCE[0].pose_key == "pranamasana"
    assert SURYA_SEQUENCE[7].pose_key == "adho_mukha_svanasana"
    assert SURYA_SEQUENCE[11].pose_key == "pranamasana"


def test_all_distinct_poses_score_above_entry_threshold():
    for key in [
        "pranamasana",
        "hastauttanasana",
        "hastapadasana",
        "ashwa_sanchalanasana",
        "dandasana",
        "ashtanga_namaskara",
        "bhujangasana",
        "adho_mukha_svanasana",
    ]:
        lm = _pose_fixture(key)
        scores, _ = score_all_poses(extract_surya_features(lm))
        assert scores[key] >= 0.70, f"{key} scored too low: {scores}"


def test_hold_smoothing_grace_and_out_of_order_rejection():
    az = SuryaNamaskarAnalyzer(hold_seconds=0.5, max_grace_frames=2)
    az.reset(fps=10.0)

    # 1. Brief noise hold (0.2s) should NOT advance beyond pose 1
    p1 = _pose_fixture("pranamasana")
    for i in range(3):
        res = az.process_landmarks(p1, i, i * 0.1)
    assert res.metrics["expected_step"] == 1

    # 2. Out-of-order pose (Dandasana when expecting Pose 1) rejected with warning
    p5 = _pose_fixture("dandasana")
    az.reset(fps=10.0)
    res_ooo = az.process_landmarks(p5, 0, 0.0)
    assert res_ooo.metrics["expected_step"] == 1
    assert res_ooo.metrics["out_of_order_warning"] is not None

    # 3. Single grace noise frame during valid hold should NOT reset hold progress
    az.reset(fps=10.0)
    ts = 0.0
    for i in range(3):  # t = 0.0, 0.1, 0.2
        az.process_landmarks(p1, i, ts)
        ts += 0.1
    # 1 noisy frame inside max_grace_frames=2
    az.process_landmarks(p5, 3, ts)
    ts += 0.1
    # Resume valid hold through 0.6s -> should verify Pose 1!
    verified = False
    for i in range(4, 9):
        r = az.process_landmarks(p1, i, ts)
        ts += 0.1
        if r.completed_rep is not None:
            verified = True
            break
    assert verified is True
    assert az.expected_idx == 1  # Advanced to Pose 2!


def test_full_12_pose_round_completion():
    az = SuryaNamaskarAnalyzer(hold_seconds=0.4)
    az.reset(fps=10.0)

    ts = 0.0
    frame_idx = 0
    for pose in SURYA_SEQUENCE:
        lm = _pose_fixture(pose.pose_key)
        advanced = False
        for _ in range(10):  # up to 1.0s per pose
            r = az.process_landmarks(lm, frame_idx, ts)
            frame_idx += 1
            ts += 0.1
            if r.completed_rep is not None:
                advanced = True
                break
        assert advanced, f"Failed to verify Pose {pose.step}: {pose.sanskrit_name}"

    summary = az.finalize_session()
    assert summary.total_reps == 1  # 1 completed round
    assert summary.valid_reps == 12  # all 12 steps verified
    assert az.expected_idx == 0  # Reset cleanly to Pose 1 for next round
    assert summary.metadata["verifier_type"] == "geometric_rule_based_not_ml"
    assert summary.metadata["disclaimer"] == SURYA_DISCLAIMER


def test_surya_api_endpoints(tmp_path):
    app = create_app()
    app.state.db_path = str(tmp_path / "surya_api.db")
    with TestClient(app) as tc:
        # Unauthenticated rejected
        assert tc.get("/api/analyze/surya/poses").status_code == 401
        with pytest.raises(WebSocketDisconnect) as exc:
            with tc.websocket_connect("/api/analyze/surya/live"):
                pass
        assert exc.value.code == 4401

        # Authenticate
        tc.post("/api/auth/register", json={"email": "surya@example.com", "password": "StrongPass!9"})

        # Poses list
        pr = tc.get("/api/analyze/surya/poses")
        assert pr.status_code == 200
        body = pr.json()
        assert len(body["poses"]) == 12
        assert body["verifier_type"] == "geometric_rule_based_not_ml"
        assert "not a clinically validated" in body["disclaimer"].lower()

        # Upload validation & temp cleanup
        before = len(glob.glob(os.path.join(tempfile.gettempdir(), "ayusetu_surya_*")))
        assert tc.post("/api/analyze/surya/upload", files={"file": ("bad.txt", b"x", "text/plain")}).status_code == 400
        assert tc.post("/api/analyze/surya/upload", files={"file": ("empty.mp4", b"", "video/mp4")}).status_code == 400
        assert len(glob.glob(os.path.join(tempfile.gettempdir(), "ayusetu_surya_*"))) == before

        # WebSocket smoke
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        _, jpg = cv2.imencode(".jpg", blank)
        b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
        with tc.websocket_connect("/api/analyze/surya/live?hold_seconds=0.4") as ws:
            ws.send_json({"type": "frame", "data": b64, "timestamp_s": 0.0})
            fr = ws.receive_json()
            assert fr["type"] == "frame_result"
            assert fr["metrics"]["expected_step"] == 1
            assert "not a clinically validated" in fr["disclaimer"].lower()
            ws.send_json({"type": "stop"})
            done = ws.receive_json()
            assert done["type"] == "session_complete"
