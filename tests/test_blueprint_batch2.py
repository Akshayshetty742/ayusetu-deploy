"""Blueprint Batch 2 tests: PDF reports, weekly planner, clear history, and account deletion."""

from __future__ import annotations

from datetime import date
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfReader

from backend.database import add_workout_rep, create_workout_session, open_db
from backend.main import create_app


def test_reports_pdf_planner_clear_history_and_delete_account(tmp_path: Path) -> None:
    db_file = tmp_path / "batch2.db"
    app = create_app()
    app.state.db_path = str(db_file)

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={
                "email": "bp2@example.com",
                "password": "StrongPassword123!",
                "full_name": "Akshaya Test",
            },
        )
        assert reg.status_code == 201
        uid = reg.json()["user"]["id"]

        # Seed preferred days + knee limitation for planner check
        client.put(
            "/api/profile",
            json={
                "goal": "Strength & Muscle Building",
                "experience_level": "Intermediate",
                "target_weekly_workouts": 3,
                "daily_calorie_target": 2200,
                "daily_protein_target": 110,
                "units": "metric",
                "voice_enabled": True,
                "preferred_exercises": ["squat", "surya_namaskar", "pushups"],
                "available_equipment": ["bodyweight", "mat"],
                "preferred_days": ["Mon", "Wed", "Fri"],
                "limitations": "mild knee soreness",
            },
        )

        # Seed 1 squat session with 1 scored rep + 1 surya session + 1 meal
        sid = create_workout_session(
            user_id=uid,
            exercise_name="squat",
            source_type="webcam",
            capture_fps=14.8,
            model_key="soft_voting_svm_rf",
            db_path=str(db_file),
        )
        with open_db(str(db_file)) as conn:
            conn.execute(
                "UPDATE workout_sessions SET total_reps=3, fsm_valid_reps=2, ml_scored_reps=1, avg_ml_prob_good=0.64, duration_seconds=22.5 WHERE id=?",
                (sid,),
            )
            conn.commit()
        add_workout_rep(
            session_id=sid,
            rep_number=1,
            depth_quality="Deep",
            duration_seconds=2.0,
            ml_status="scored",
            ml_prob_good=0.64,
            ml_label="good",
            ml_confidence_flag="normal",
            db_path=str(db_file),
        )

        today = date.today().isoformat()
        client.post(
            "/api/nutrition",
            json={
                "meal_name": "Idli Sambar",
                "meal_date": today,
                "meal_type": "breakfast",
                "quantity": "3 pieces",
                "calories": 420,
                "protein_g": 15,
                "carbs_g": 70,
                "fat_g": 8,
            },
        )

        # 1. Reports Summary JSON (weekly & monthly)
        for period in ("weekly", "monthly"):
            sr = client.get(f"/api/reports/summary?period={period}")
            assert sr.status_code == 200
            body = sr.json()
            assert body["period"] == period
            assert body["activity"]["total_sessions"] == 1
            assert body["trends"]["squat_avg_ml_prob_good"] == 0.64
            assert body["nutrition"]["logged_days"] == 1
            assert body["nutrition"]["avg_calories"] == 420.0
            assert "disclaimers" in body

        # 2. Downloadable PDF Report validation with pypdf
        for period in ("weekly", "monthly"):
            pr = client.get(f"/api/reports/export/pdf?period={period}")
            assert pr.status_code == 200
            assert pr.headers["content-type"] == "application/pdf"
            assert pr.content.startswith(b"%PDF")
            reader = PdfReader(BytesIO(pr.content))
            text = " ".join("\n".join(page.extract_text() or "" for page in reader.pages).split())
            assert "AYUSETU" in text
            assert "Akshaya Test" in text
            assert "Squat" in text
            assert "420.0 kcal" in text
            assert "NOT a clinical diagnosis" in text

        # 3. Weekly Planner reflects completed day & knee limitation safety
        pl = client.get("/api/planner/weekly")
        assert pl.status_code == 200
        pbody = pl.json()
        assert len(pbody["schedule"]) == 7
        assert pbody["completed_sessions"] == 1
        for day_item in pbody["schedule"]:
            if day_item["status"] in ("pending", "missed"):
                assert day_item["planned_exercise"] != "squat"
                assert day_item["planned_exercise"] != "lunges"

        # 4. Clear Workout History requires confirm=true
        assert client.delete("/api/sessions").status_code == 400
        clr = client.delete("/api/sessions?confirm=true")
        assert clr.status_code == 200
        assert clr.json()["deleted_sessions"] == 1
        assert client.get("/api/sessions").json()["sessions"] == []
        with open_db(str(db_file)) as conn:
            assert conn.execute("SELECT COUNT(*) FROM workout_reps").fetchone()[0] == 0

        # 5. Delete Account requires confirm=true and cascades all data
        assert client.delete("/api/account").status_code == 400
        del_acc = client.delete("/api/account?confirm=true")
        assert del_acc.status_code == 200
        assert del_acc.json()["deleted"] is True

        # Session invalid after deletion
        assert client.get("/api/auth/me").status_code == 401
        with open_db(str(db_file)) as conn:
            for tbl in ("users", "user_profiles", "auth_sessions", "nutrition_logs", "workout_sessions"):
                assert conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0] == 0
