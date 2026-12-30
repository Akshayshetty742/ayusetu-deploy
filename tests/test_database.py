"""Unit tests for Stage 1 SQLite database schema and integrity."""

import sqlite3
import pytest

from backend.auth import register_user
from backend.database import (
    add_workout_rep,
    create_workout_session,
    get_session_reps,
    init_db,
    list_tables,
    open_db,
)

EXPECTED_TABLES = sorted([
    "auth_sessions",
    "nutrition_logs",
    "program_completions",
    "rehab_programs",
    "recommendations_log",
    "user_profiles",
    "users",
    "workout_reps",
    "workout_sessions",
])


def test_schema_creates_all_9_tables_and_seeds_programs(tmp_path):
    db = str(tmp_path / "test.db")
    init_db(db)
    assert list_tables(db) == EXPECTED_TABLES

    with open_db(db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM rehab_programs").fetchone()[0]
    assert count == 3

    # Re-running init_db is idempotent
    init_db(db)
    with open_db(db) as conn:
        count2 = conn.execute("SELECT COUNT(*) FROM rehab_programs").fetchone()[0]
    assert count2 == 3


def test_workout_session_and_rep_crud_plus_fk_cascade(tmp_path):
    db = str(tmp_path / "test.db")
    init_db(db)
    user = register_user("athlete@example.com", "StrongPass!1", "Alex", db_path=db, bcrypt_rounds=4)

    sid = create_workout_session(
        user["id"],
        "squat",
        "upload",
        capture_fps=29.97,
        model_key="soft_voting_svm_rf",
        fps_mismatch_warning=True,
        notes="stage 1 test",
        db_path=db,
    )
    add_workout_rep(
        sid,
        1,
        start_frame=10,
        inflection_frame=28,
        end_frame=48,
        min_knee_angle=82.5,
        depth_quality="parallel",
        duration_seconds=1.3,
        max_torso_incline=18.2,
        min_valgus_ratio=0.91,
        fsm_warnings=[],
        ml_status="scored",
        ml_prob_good=0.73,
        ml_label="good",
        ml_confidence_flag="normal",
        ml_model_key="soft_voting_svm_rf",
        features={"rep_duration_seconds": 1.3},
        db_path=db,
    )
    add_workout_rep(
        sid,
        2,
        ml_status="insufficient_landmarks",
        ml_reason="Lower-body visibility below threshold.",
        db_path=db,
    )

    reps = get_session_reps(sid, db_path=db)
    assert len(reps) == 2
    assert reps[0]["ml_status"] == "scored"
    assert reps[1]["ml_status"] == "insufficient_landmarks"
    assert reps[1]["ml_prob_good"] is None

    # Duplicate (session_id, rep_number) rejected
    with pytest.raises(sqlite3.IntegrityError):
        add_workout_rep(sid, 1, db_path=db)

    # Deleting user cascades to sessions & reps
    with open_db(db) as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (user["id"],))
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM workout_sessions").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM workout_reps").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM user_profiles").fetchone()[0] == 0
