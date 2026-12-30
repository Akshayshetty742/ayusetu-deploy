"""Stage 2 FastAPI TestClient end-to-end tests."""

import base64
import glob
import os
from pathlib import Path
import tempfile

import cv2
from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from backend.config import SESSION_COOKIE_NAME
from backend.main import create_app

DEMO_VIDEO = Path(r"C:\Users\shett\OneDrive\Desktop\AYUSETU_DATASET_DEVELOPMENT\tests\data\demo_squats.mp4")


@pytest.fixture()
def client(tmp_path):
    app = create_app()
    app.state.db_path = str(tmp_path / "api_test.db")
    with TestClient(app) as tc:
        yield tc


def _register(client: TestClient, email: str = "test@example.com", password: str = "StrongPass!9"):
    return client.post(
        "/api/auth/register",
        json={"email": email, "password": password, "full_name": "Test Athlete"},
    )


def _count_upload_tempfiles() -> int:
    return len(glob.glob(os.path.join(tempfile.gettempdir(), "ayusetu_upload_*")))


def test_health_and_unauthenticated_rejections(client: TestClient):
    h = client.get("/api/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert "soft_voting_svm_rf" in body["available_models"]
    assert "random_forest_tuned" in body["available_models"]
    assert "NOT a clinical diagnosis" in body["disclaimer"]

    for method, url in [
        ("GET", "/api/auth/me"),
        ("GET", "/api/dashboard"),
        ("GET", "/api/profile"),
        ("GET", "/api/sessions"),
        ("GET", "/api/programs"),
        ("GET", "/api/nutrition"),
        ("GET", "/api/recommendations"),
        ("GET", "/api/analyze/models"),
    ]:
        r = client.request(method, url)
        assert r.status_code == 401, f"Expected 401 on {method} {url}, got {r.status_code}"

    # Unauthenticated WebSocket rejected with 4401
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/api/analyze/live"):
            pass
    assert exc.value.code == 4401


def test_auth_cookies_login_logout_flow(client: TestClient):
    r_reg = _register(client)
    assert r_reg.status_code == 201
    set_cookie = r_reg.headers.get("set-cookie", "").lower()
    assert SESSION_COOKIE_NAME in set_cookie
    assert "httponly" in set_cookie
    assert "samesite=lax" in set_cookie
    assert "password_hash" not in r_reg.text

    # Duplicate email rejected
    assert _register(client).status_code == 400

    # Authenticated /me
    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["user"]["email"] == "test@example.com"

    # Logout clears session
    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/auth/me").status_code == 401

    # Bad password rejected
    assert (
        client.post(
            "/api/auth/login",
            json={"email": "test@example.com", "password": "WrongPassword!"},
        ).status_code
        == 401
    )

    # Valid login restores access
    login = client.post(
        "/api/auth/login",
        json={"email": "test@example.com", "password": "StrongPass!9"},
    )
    assert login.status_code == 200
    assert client.get("/api/auth/me").status_code == 200


def test_upload_validation_and_temp_cleanup(client: TestClient):
    _register(client)
    before = _count_upload_tempfiles()

    # Unsupported extension
    r_ext = client.post(
        "/api/analyze/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert r_ext.status_code == 400

    # Empty mp4
    r_empty = client.post(
        "/api/analyze/upload",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert r_empty.status_code == 400

    # Corrupt fake mp4
    r_bad = client.post(
        "/api/analyze/upload",
        files={"file": ("fake.mp4", b"not a real video file at all", "video/mp4")},
    )
    assert r_bad.status_code == 400

    # Unsupported model_key
    r_mod = client.post(
        "/api/analyze/upload?model_key=nonexistent",
        files={"file": ("x.mp4", b"123", "video/mp4")},
    )
    assert r_mod.status_code == 400

    assert _count_upload_tempfiles() == before


@pytest.mark.skipif(not DEMO_VIDEO.is_file(), reason="demo_squats.mp4 not present")
def test_end_to_end_upload_analysis_demo_squats(client: TestClient):
    _register(client, email="video@example.com")
    before = _count_upload_tempfiles()

    with open(DEMO_VIDEO, "rb") as f:
        r = client.post(
            "/api/analyze/upload?model_key=soft_voting_svm_rf&notes=e2e",
            files={"file": ("demo_squats.mp4", f, "video/mp4")},
        )
    assert r.status_code == 200, r.text
    assert _count_upload_tempfiles() == before, "Temp upload file leaked!"

    data = r.json()
    assert data["exercise_name"] == "squat"
    assert data["source_type"] == "upload"
    assert data["model_key"] == "soft_voting_svm_rf"
    assert data["frames_seen"] > 100
    assert data["frames_detected"] > 50
    assert data["fps_mismatch_warning"] is True  # demo_squats is 29.97 FPS vs 15.0 training FPS
    assert "NOT a clinical diagnosis" in data["disclaimer"]

    # Verify session persisted in DB & detail endpoint matches
    sid = data["session_id"]
    sess_list = client.get("/api/sessions").json()["sessions"]
    assert len(sess_list) == 1 and sess_list[0]["id"] == sid

    detail = client.get(f"/api/sessions/{sid}")
    assert detail.status_code == 200
    assert len(detail.json()["reps"]) == data["total_reps"]

    # Another user cannot view or delete this session
    _register(client, email="other@example.com")
    assert client.get(f"/api/sessions/{sid}").status_code == 404
    assert client.delete(f"/api/sessions/{sid}").status_code == 404


def test_websocket_live_frame_analysis(client: TestClient):
    _register(client, email="live@example.com")
    if DEMO_VIDEO.is_file():
        cap = cv2.VideoCapture(str(DEMO_VIDEO))
        ok, frame = cap.read()
        cap.release()
        assert ok
        ok_enc, jpg = cv2.imencode(".jpg", frame)
        assert ok_enc
        b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
    else:
        import numpy as np
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        _, jpg = cv2.imencode(".jpg", blank)
        b64 = base64.b64encode(jpg.tobytes()).decode("ascii")

    with client.websocket_connect("/api/analyze/live?model_key=random_forest_tuned") as ws:
        ws.send_json({"type": "frame", "data": b64, "timestamp_s": 0.0, "fps": 15.0})
        res = ws.receive_json()
        assert res["type"] == "frame_result"
        assert "phase" in res and "rep_count" in res and "disclaimer" in res
        ws.send_json({"type": "stop"})
        done = ws.receive_json()
        assert done["type"] == "session_complete"


def test_platform_crud_dashboard_profile_programs_nutrition_recs(client: TestClient):
    _register(client, email="crud@example.com")

    # Profile update
    up = client.put(
        "/api/profile",
        json={
            "goal": "Rehabilitation & Joint Mobility",
            "experience_level": "Intermediate",
            "target_weekly_workouts": 3,
            "daily_calorie_target": 2100,
            "daily_protein_target": 120.0,
            "units": "metric",
            "voice_enabled": True,
            "notes": "Focus on knee tracking",
        },
    )
    assert up.status_code == 200
    assert up.json()["profile"]["goal"] == "Rehabilitation & Joint Mobility"

    # Programs & completion
    progs = client.get("/api/programs").json()["programs"]
    assert len(progs) == 3
    pid = progs[0]["id"]
    comp = client.post(f"/api/programs/{pid}/complete", json={"week_number": 1, "notes": "Done"})
    assert comp.status_code == 200
    progs_after = client.get("/api/programs").json()["programs"]
    assert len(progs_after[0]["completed_weeks"]) == 1

    # Nutrition CRUD + disclaimer
    n_create = client.post(
        "/api/nutrition",
        json={
            "meal_name": "Dal & Rice",
            "meal_date": "2026-12-22",
            "calories": 520,
            "protein_g": 22,
            "carbs_g": 78,
            "fat_g": 10,
        },
    )
    assert n_create.status_code == 201
    assert "general wellness" in n_create.json()["disclaimer"].lower()
    nid = n_create.json()["log"]["id"]

    n_list = client.get("/api/nutrition?meal_date=2026-12-22")
    assert n_list.status_code == 200
    assert n_list.json()["totals"]["calories"] == 520.0
    assert "general wellness" in n_list.json()["disclaimer"].lower()

    # Recommendations + acknowledge
    recs_r = client.get("/api/recommendations")
    assert recs_r.status_code == 200
    recs = recs_r.json()["recommendations"]
    assert len(recs) >= 2  # Consistency + Rehab Pacing
    rid = recs[0]["id"]
    assert client.post(f"/api/recommendations/{rid}/acknowledge").status_code == 200

    # Dashboard aggregates everything cleanly
    dash = client.get("/api/dashboard")
    assert dash.status_code == 200
    kpis = dash.json()["kpis"]
    assert kpis["program_weeks_completed"] == 1
    assert kpis["target_weekly_workouts"] == 3
    assert "NOT a clinical diagnosis" in dash.json()["research_disclaimer"]

    # Delete nutrition entry
    assert client.delete(f"/api/nutrition/{nid}").status_code == 200
    assert client.delete(f"/api/nutrition/{nid}").status_code == 404
