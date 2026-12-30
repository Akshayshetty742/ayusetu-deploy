"""Blueprint Batch 1 tests: migrations, extended profile, nutrition, notes, and E7 recs."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient

from backend.database import add_workout_rep, create_workout_session, init_db
from backend.main import create_app


def test_safe_migration_preserves_existing_rows(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy.db"
    # Simulate legacy pre-Batch-1 schema without new columns
    conn = sqlite3.connect(str(db_file))
    conn.executescript(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            full_name TEXT NOT NULL DEFAULT '',
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc'))
        );
        CREATE TABLE user_profiles (
            user_id INTEGER PRIMARY KEY,
            goal TEXT NOT NULL DEFAULT 'General Fitness & Posture',
            experience_level TEXT NOT NULL DEFAULT 'Beginner',
            target_weekly_workouts INTEGER NOT NULL DEFAULT 4,
            daily_calorie_target INTEGER NOT NULL DEFAULT 2000,
            daily_protein_target REAL NOT NULL DEFAULT 90.0,
            units TEXT NOT NULL DEFAULT 'metric',
            voice_enabled INTEGER NOT NULL DEFAULT 1,
            notes TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT (datetime('now', 'utc'))
        );
        CREATE TABLE nutrition_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            meal_name TEXT NOT NULL,
            meal_date TEXT NOT NULL,
            calories REAL NOT NULL,
            protein_g REAL NOT NULL DEFAULT 0.0,
            carbs_g REAL NOT NULL DEFAULT 0.0,
            fat_g REAL NOT NULL DEFAULT 0.0,
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc'))
        );
        INSERT INTO users (email, full_name, password_hash) VALUES ('old@example.com', 'Old User', 'hash');
        INSERT INTO user_profiles (user_id, goal) VALUES (1, 'Weight Management');
        INSERT INTO nutrition_logs (user_id, meal_name, meal_date, calories) VALUES (1, 'Poha', '2026-12-20', 300);
        """
    )
    conn.commit()
    conn.close()

    # Run idempotent migration twice
    init_db(str(db_file))
    init_db(str(db_file))

    conn2 = sqlite3.connect(str(db_file))
    conn2.row_factory = sqlite3.Row
    prof = dict(conn2.execute("SELECT * FROM user_profiles WHERE user_id = 1").fetchone())
    meal = dict(conn2.execute("SELECT * FROM nutrition_logs WHERE id = 1").fetchone())
    conn2.close()

    assert prof["goal"] == "Weight Management"
    assert prof["age"] is None
    assert prof["height_cm"] is None
    assert prof["weight_kg"] is None
    assert prof["limitations"] == ""
    assert "squat" in prof["preferred_exercises"]
    assert meal["meal_name"] == "Poha"
    assert meal["meal_type"] == "snack"
    assert meal["quantity"] == "1 serving"


def test_extended_profile_nutrition_notes_and_e7_recommendations(tmp_path: Path) -> None:
    db_file = tmp_path / "batch1.db"
    app = create_app()
    app.state.db_path = str(db_file)

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={
                "email": "bp1@example.com",
                "password": "StrongPassword123!",
                "full_name": "Blueprint Tester",
            },
        )
        assert reg.status_code == 201
        uid = reg.json()["user"]["id"]

        # 1. Extended profile update & round-trip (including /api/auth/me)
        upd = client.put(
            "/api/profile",
            json={
                "goal": "Strength & Muscle Building",
                "experience_level": "Intermediate",
                "target_weekly_workouts": 4,
                "daily_calorie_target": 2400,
                "daily_protein_target": 120,
                "units": "metric",
                "voice_enabled": True,
                "notes": "Morning lifter",
                "age": 24,
                "height_cm": 175.5,
                "weight_kg": 72.0,
                "preferred_exercises": ["squat", "pushups", "surya_namaskar"],
                "available_equipment": ["bodyweight", "mat", "dumbbells"],
                "limitations": "mild right knee pain",
            },
        )
        assert upd.status_code == 200
        prof = upd.json()["profile"]
        assert prof["age"] == 24
        assert prof["height_cm"] == 175.5
        assert prof["weight_kg"] == 72.0
        assert prof["preferred_exercises"] == ["squat", "pushups", "surya_namaskar"]
        assert prof["available_equipment"] == ["bodyweight", "mat", "dumbbells"]
        assert prof["limitations"] == "mild right knee pain"

        me_prof = client.get("/api/auth/me").json()["profile"]
        assert me_prof["age"] == 24
        assert me_prof["limitations"] == "mild right knee pain"

        # 2. Nutrition meal_type, quantity, history, and suggestions
        today = date.today().isoformat()
        yesterday = (date.today() - timedelta(days=1)).isoformat()

        assert (
            client.post(
                "/api/nutrition",
                json={"meal_name": "Bad type", "meal_date": today, "meal_type": "brunch", "calories": 100},
            ).status_code
            == 400
        )

        m1 = client.post(
            "/api/nutrition",
            json={
                "meal_name": "Oats & Whey",
                "meal_date": today,
                "meal_type": "breakfast",
                "quantity": "1 big bowl",
                "calories": 480,
                "protein_g": 32,
                "carbs_g": 56,
                "fat_g": 12,
            },
        )
        assert m1.status_code == 201
        assert m1.json()["log"]["meal_type"] == "breakfast"
        assert m1.json()["log"]["quantity"] == "1 big bowl"

        m2 = client.post(
            "/api/nutrition",
            json={
                "meal_name": "Dal Rice",
                "meal_date": yesterday,
                "meal_type": "lunch",
                "quantity": "2 cups",
                "calories": 550,
                "protein_g": 20,
            },
        )
        assert m2.status_code == 201

        hist = client.get("/api/nutrition/history?days=7")
        assert hist.status_code == 200
        assert hist.json()["logged_days"] == 2
        assert hist.json()["averages"]["calories"] == 515.0

        sugs = client.get("/api/nutrition/suggestions")
        assert sugs.status_code == 200
        assert sugs.json()["goal"] == "Strength & Muscle Building"
        assert len(sugs.json()["suggestions"]) >= 3
        assert "not medical" in sugs.json()["disclaimer"].lower()

        # 3. Session Notes PATCH
        sid = create_workout_session(
            user_id=uid,
            exercise_name="squat",
            source_type="webcam",
            capture_fps=14.5,
            model_key="soft_voting_svm_rf",
            db_path=str(db_file),
        )
        add_workout_rep(
            session_id=sid,
            rep_number=1,
            depth_quality="Target / Parallel",
            duration_seconds=1.8,
            ml_status="scored",
            ml_prob_good=0.41,
            ml_label="bad",
            ml_confidence_flag="low_confidence",
            db_path=str(db_file),
        )
        note_res = client.patch(
            f"/api/sessions/{sid}/notes",
            json={"notes": "Felt tighter on left ankle; good lighting."},
        )
        assert note_res.status_code == 200
        assert note_res.json()["notes"] == "Felt tighter on left ankle; good lighting."

        detail = client.get(f"/api/sessions/{sid}").json()["session"]
        assert detail["notes"] == "Felt tighter on left ankle; good lighting."

        assert (
            client.patch("/api/sessions/99999/notes", json={"notes": "nope"}).status_code == 404
        )

        # 4. Experiment E7: goals_only vs quality_aware recommendations + knee limitation safety
        go = client.get("/api/recommendations?mode=goals_only")
        assert go.status_code == 200
        go_items = go.json()["recommendations"]
        go_cats = {r["category"] for r in go_items}
        assert "Safety & Limitations" in go_cats
        assert "Goal Plan" in go_cats
        # goals_only MUST NOT inspect workout ML/consistency/nutrition signals
        assert "ML Quality Trend" not in go_cats
        assert "Consistency" not in go_cats
        assert "Nutrition (General Wellness)" not in go_cats
        # Knee limitation must steer away from squat/lunges in Goal Plan
        goal_plan = next(r for r in go_items if r["category"] == "Goal Plan")
        assert "squat" not in goal_plan["message"].lower()
        assert "lunge" not in goal_plan["message"].lower()

        qa = client.get("/api/recommendations?mode=quality_aware")
        assert qa.status_code == 200
        qa_cats = {r["category"] for r in qa.json()["recommendations"]}
        assert "Safety & Limitations" in qa_cats
        assert "ML Quality Trend" in qa_cats
        assert "Consistency" in qa_cats
        assert "Nutrition (General Wellness)" in qa_cats
