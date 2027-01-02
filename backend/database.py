"""SQLite database layer for AYUSETU v2.

Schema (9 tables):
1. users
2. auth_sessions
3. user_profiles
4. workout_sessions
5. workout_reps
6. nutrition_logs
7. rehab_programs
8. program_completions
9. recommendations_log

All queries are strictly parameterized and connections are always closed.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Generator, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from backend.config import DEFAULT_DB_PATH, MODEL_VERSION

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # pragma: no cover - optional when using SQLite only
    psycopg = None  # type: ignore[assignment]
    dict_row = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

DB_ERRORS: Tuple[type[BaseException], ...] = (
    (sqlite3.Error, psycopg.Error) if psycopg is not None else (sqlite3.Error,)
)
INTEGRITY_ERRORS: Tuple[type[BaseException], ...] = (
    (sqlite3.IntegrityError, psycopg.errors.IntegrityError)
    if psycopg is not None
    else (sqlite3.IntegrityError,)
)

_PG_UTC_NOW_EXPR = "to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS')"
_INSERT_INTO_RE = re.compile(r"^\s*INSERT\s+INTO\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", re.IGNORECASE)
_INSERT_OR_IGNORE_RE = re.compile(r"^\s*INSERT\s+OR\s+IGNORE\s+INTO\s+", re.IGNORECASE)
_DATETIME_NOW_RE = re.compile(r"datetime\(\s*'now'\s*,\s*'utc'\s*\)", re.IGNORECASE)

_TABLES_WITH_ID_PK = {
    "users",
    "auth_sessions",
    "workout_sessions",
    "workout_reps",
    "nutrition_logs",
    "rehab_programs",
    "program_completions",
    "recommendations_log",
}

VALID_GOALS = [
    "Rehabilitation & Joint Mobility",
    "Strength & Muscle Building",
    "Cardiovascular Endurance",
    "Weight Management",
    "General Fitness & Posture",
]

VALID_EXPERIENCE_LEVELS = ["Beginner", "Intermediate", "Advanced"]

VALID_SOURCE_TYPES = ["webcam", "upload"]

VALID_ML_STATUSES = ["scored", "insufficient_landmarks", "unavailable"]

VALID_MEAL_TYPES = ["breakfast", "lunch", "dinner", "snack"]
VALID_EXERCISES = [
    "squat",
    "surya_namaskar",
    "pushups",
    "bicep_curls",
    "lunges",
    "plank",
    "jumping_jacks",
]
VALID_EQUIPMENT = ["bodyweight", "mat", "resistance_bands", "dumbbells", "chair"]
VALID_DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

DEFAULT_REHAB_PROGRAMS = [
    {
        "slug": "knee-stability-starter",
        "title": "Knee Stability & Squat Control",
        "category": "Lower Body Rehab",
        "difficulty": "Beginner",
        "duration_weeks": 4,
        "sessions_per_week": 3,
        "target_exercise": "squat",
        "description": (
            "Progressive bodyweight squat control focusing on knee alignment, "
            "controlled tempo, and consistent standing calibration."
        ),
        "plan_json": json.dumps(
            [
                {"week": 1, "sets": 2, "reps": 8, "cue": "Slow 3s descent, front-facing camera"},
                {"week": 2, "sets": 3, "reps": 8, "cue": "Track knees over toes"},
                {"week": 3, "sets": 3, "reps": 10, "cue": "Pause 1s at bottom"},
                {"week": 4, "sets": 3, "reps": 12, "cue": "Balanced tempo ascent & descent"},
            ]
        ),
    },
    {
        "slug": "mobility-depth-foundation",
        "title": "Mobility & Full-Range Squat Foundation",
        "category": "Joint Mobility",
        "difficulty": "Intermediate",
        "duration_weeks": 4,
        "sessions_per_week": 3,
        "target_exercise": "squat",
        "description": (
            "Builds repeatable depth and balanced hip/knee flexion using "
            "front-view biomechanical feedback."
        ),
        "plan_json": json.dumps(
            [
                {"week": 1, "sets": 3, "reps": 8, "cue": "Consistent stance width"},
                {"week": 2, "sets": 3, "reps": 10, "cue": "Symmetric left/right flexion"},
                {"week": 3, "sets": 4, "reps": 10, "cue": "Smooth transition at bottom"},
                {"week": 4, "sets": 4, "reps": 12, "cue": "Controlled full-ROM reps"},
            ]
        ),
    },
    {
        "slug": "surya-namaskar-coming-soon",
        "title": "Surya Namaskar 12-Pose Flow (Phase 8 Preview)",
        "category": "Flow & Mobility",
        "difficulty": "Beginner",
        "duration_weeks": 6,
        "sessions_per_week": 4,
        "target_exercise": "surya_namaskar",
        "description": (
            "Placeholder program slot reserved for the upcoming Phase 8 "
            "12-pose Surya Namaskar sequence analyzer."
        ),
        "plan_json": json.dumps(
            [{"phase": "coming_soon", "note": "Analyzer plugin slot reserved for Phase 8."}]
        ),
    },
]


def _normalize_database_url(raw_url: str) -> str:
    """Normalize postgres:// URLs for psycopg and enforce SSL for remote hosts (e.g. Neon)."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host and host not in ("localhost", "127.0.0.1", "::1"):
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        if "sslmode" not in query:
            query["sslmode"] = "require"
            parsed = parsed._replace(query=urlencode(query))
            url = urlunparse(parsed)
    return url


def get_database_url(db_path: Optional[str] = None) -> Optional[str]:
    """Return normalized PostgreSQL URL when active, or None to use SQLite.

    Explicit non-postgres `db_path` arguments (such as pytest temp `.db` files)
    always stay on SQLite even if `DATABASE_URL` is present in the environment.
    """
    if db_path is not None:
        if db_path.startswith(("postgres://", "postgresql://")):
            return _normalize_database_url(db_path)
        return None
    raw = (os.environ.get("DATABASE_URL") or "").strip()
    if not raw:
        return None
    return _normalize_database_url(raw)


def _replace_qmark_placeholders(sql: str) -> str:
    """Replace `?` parameter placeholders outside single-quoted string literals with `%s`."""
    out: List[str] = []
    in_single = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out.append(ch)
            if in_single and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single = not in_single
        elif ch == "?" and not in_single:
            out.append("%s")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _translate_sql_for_pg(sql: str) -> Tuple[str, bool]:
    """Translate parameterized SQLite-flavored SQL to PostgreSQL syntax.

    Returns `(pg_sql, returns_id)` where `returns_id` is True when `RETURNING id`
    was appended so `cur.lastrowid` can be populated.
    """
    stripped = sql.strip()
    has_trailing_semi = stripped.endswith(";")
    core = stripped[:-1].rstrip() if has_trailing_semi else stripped

    core = _DATETIME_NOW_RE.sub(_PG_UTC_NOW_EXPR, core)

    insert_or_ignore = False
    if _INSERT_OR_IGNORE_RE.match(core):
        insert_or_ignore = True
        core = _INSERT_OR_IGNORE_RE.sub("INSERT INTO ", core, count=1)

    core = _replace_qmark_placeholders(core)

    returns_id = False
    upper = core.upper()
    if insert_or_ignore and "ON CONFLICT" not in upper:
        core = f"{core} ON CONFLICT DO NOTHING"
    elif "RETURNING" not in upper and "ON CONFLICT" not in upper:
        m = _INSERT_INTO_RE.match(core)
        if m and m.group(1).lower() in _TABLES_WITH_ID_PK:
            core = f"{core} RETURNING id"
            returns_id = True

    return core, returns_id


class _PgCursor:
    """Thin cursor wrapper exposing sqlite3.Cursor-compatible attributes."""

    def __init__(self, cursor: Any, lastrowid: Optional[int] = None) -> None:
        self._cursor = cursor
        self.lastrowid = lastrowid

    @property
    def rowcount(self) -> int:
        return int(self._cursor.rowcount)

    def fetchone(self) -> Optional[Dict[str, Any]]:
        return self._cursor.fetchone()

    def fetchall(self) -> List[Dict[str, Any]]:
        return list(self._cursor.fetchall())


class _PgConnection:
    """Thin connection wrapper providing the subset of sqlite3.Connection used by AYUSETU."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self.is_postgres = True

    def execute(self, sql: str, params: Tuple[Any, ...] | List[Any] = ()) -> _PgCursor:
        pg_sql, returns_id = _translate_sql_for_pg(sql)
        cur = self._conn.cursor()
        if params:
            cur.execute(pg_sql, tuple(params))
        else:
            cur.execute(pg_sql)
        lastrowid: Optional[int] = None
        if returns_id:
            row = cur.fetchone()
            if row is not None and "id" in row:
                lastrowid = int(row["id"])
        return _PgCursor(cur, lastrowid=lastrowid)

    def executescript(self, script: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute(script)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


def get_db_path(db_path: Optional[str] = None) -> str:
    pg_url = get_database_url(db_path)
    if pg_url is not None:
        parsed = urlparse(pg_url)
        return f"postgresql://{parsed.hostname or 'unknown'}{parsed.path or ''}"
    return str(Path(db_path or DEFAULT_DB_PATH).resolve())


@contextmanager
def open_db(db_path: Optional[str] = None) -> Generator[Any, None, None]:
    """Yield an open PostgreSQL (if DATABASE_URL is set) or SQLite connection; always close."""
    pg_url = get_database_url(db_path)
    if pg_url is not None:
        if psycopg is None:
            raise RuntimeError(
                "DATABASE_URL is set but psycopg is not installed. "
                "Install dependencies with `pip install -r requirements.txt`."
            )
        safe_target = get_db_path(db_path)
        raw_conn = psycopg.connect(pg_url, row_factory=dict_row)
        conn = _PgConnection(raw_conn)
        try:
            yield conn
        except DB_ERRORS:
            conn.rollback()
            logger.exception("PostgreSQL error on database %s", safe_target)
            raise
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()
        return

    resolved = get_db_path(db_path)
    sqlite_conn = sqlite3.connect(resolved)
    sqlite_conn.row_factory = sqlite3.Row
    try:
        sqlite_conn.execute("PRAGMA foreign_keys = ON;")
        yield sqlite_conn
    except sqlite3.Error:
        sqlite_conn.rollback()
        logger.exception("SQLite error on database %s", resolved)
        raise
    except BaseException:
        sqlite_conn.rollback()
        raise
    finally:
        sqlite_conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    full_name TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc'))
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token_hash TEXT NOT NULL UNIQUE,
    user_id INTEGER NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_user ON auth_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_expires ON auth_sessions(expires_at);

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id INTEGER PRIMARY KEY,
    goal TEXT NOT NULL DEFAULT 'General Fitness & Posture',
    experience_level TEXT NOT NULL DEFAULT 'Beginner',
    target_weekly_workouts INTEGER NOT NULL DEFAULT 4 CHECK (target_weekly_workouts BETWEEN 1 AND 14),
    daily_calorie_target INTEGER NOT NULL DEFAULT 2000 CHECK (daily_calorie_target >= 800),
    daily_protein_target REAL NOT NULL DEFAULT 90.0 CHECK (daily_protein_target >= 0),
    units TEXT NOT NULL DEFAULT 'metric' CHECK (units IN ('metric', 'imperial')),
    voice_enabled INTEGER NOT NULL DEFAULT 1,
    notes TEXT NOT NULL DEFAULT '',
    age INTEGER,
    height_cm REAL,
    weight_kg REAL,
    preferred_exercises TEXT NOT NULL DEFAULT '["squat","surya_namaskar"]',
    available_equipment TEXT NOT NULL DEFAULT '["bodyweight"]',
    preferred_days TEXT NOT NULL DEFAULT '["Mon","Wed","Fri"]',
    limitations TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS workout_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    exercise_name TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type IN ('webcam', 'upload')),
    started_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
    ended_at TEXT,
    duration_seconds REAL NOT NULL DEFAULT 0.0 CHECK (duration_seconds >= 0),
    capture_fps REAL,
    total_reps INTEGER NOT NULL DEFAULT 0 CHECK (total_reps >= 0),
    fsm_valid_reps INTEGER NOT NULL DEFAULT 0 CHECK (fsm_valid_reps >= 0),
    ml_scored_reps INTEGER NOT NULL DEFAULT 0 CHECK (ml_scored_reps >= 0),
    avg_ml_prob_good REAL,
    model_key TEXT,
    model_version TEXT,
    fps_mismatch_warning INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_workout_sessions_user_started ON workout_sessions(user_id, started_at DESC);

CREATE TABLE IF NOT EXISTS workout_reps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    rep_number INTEGER NOT NULL CHECK (rep_number >= 1),
    start_frame INTEGER,
    inflection_frame INTEGER,
    end_frame INTEGER,
    min_knee_angle REAL,
    depth_quality TEXT,
    duration_seconds REAL CHECK (duration_seconds >= 0),
    max_torso_incline REAL,
    min_valgus_ratio REAL,
    fsm_warnings_json TEXT NOT NULL DEFAULT '[]',
    ml_status TEXT NOT NULL DEFAULT 'unavailable'
        CHECK (ml_status IN ('scored', 'insufficient_landmarks', 'unavailable')),
    ml_reason TEXT,
    ml_prob_good REAL,
    ml_label TEXT CHECK (ml_label IS NULL OR ml_label IN ('good', 'bad')),
    ml_confidence_flag TEXT CHECK (ml_confidence_flag IS NULL OR ml_confidence_flag IN ('normal', 'low_confidence')),
    ml_model_key TEXT,
    features_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
    UNIQUE (session_id, rep_number),
    FOREIGN KEY (session_id) REFERENCES workout_sessions(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_workout_reps_session ON workout_reps(session_id, rep_number);

CREATE TABLE IF NOT EXISTS nutrition_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    meal_name TEXT NOT NULL,
    meal_date TEXT NOT NULL,
    meal_type TEXT NOT NULL DEFAULT 'snack',
    quantity TEXT NOT NULL DEFAULT '1 serving',
    calories REAL NOT NULL CHECK (calories >= 0),
    protein_g REAL NOT NULL DEFAULT 0.0 CHECK (protein_g >= 0),
    carbs_g REAL NOT NULL DEFAULT 0.0 CHECK (carbs_g >= 0),
    fat_g REAL NOT NULL DEFAULT 0.0 CHECK (fat_g >= 0),
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_nutrition_user_date ON nutrition_logs(user_id, meal_date DESC);

CREATE TABLE IF NOT EXISTS rehab_programs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    difficulty TEXT NOT NULL CHECK (difficulty IN ('Beginner', 'Intermediate', 'Advanced')),
    duration_weeks INTEGER NOT NULL CHECK (duration_weeks >= 1),
    sessions_per_week INTEGER NOT NULL CHECK (sessions_per_week >= 1),
    target_exercise TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    plan_json TEXT NOT NULL DEFAULT '[]',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc'))
);

CREATE TABLE IF NOT EXISTS program_completions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    program_id INTEGER NOT NULL,
    week_number INTEGER NOT NULL CHECK (week_number >= 1),
    completed_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
    notes TEXT NOT NULL DEFAULT '',
    UNIQUE (user_id, program_id, week_number),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (program_id) REFERENCES rehab_programs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_program_completions_user ON program_completions(user_id, program_id);

CREATE TABLE IF NOT EXISTS recommendations_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    category TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'Medium' CHECK (priority IN ('Low', 'Medium', 'High')),
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    acknowledged INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_recommendations_user_created ON recommendations_log(user_id, created_at DESC);
"""


PG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS'))
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    id SERIAL PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS'))
);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_user ON auth_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_expires ON auth_sessions(expires_at);

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    goal TEXT NOT NULL DEFAULT 'General Fitness & Posture',
    experience_level TEXT NOT NULL DEFAULT 'Beginner',
    target_weekly_workouts INTEGER NOT NULL DEFAULT 4 CHECK (target_weekly_workouts BETWEEN 1 AND 14),
    daily_calorie_target INTEGER NOT NULL DEFAULT 2000 CHECK (daily_calorie_target >= 800),
    daily_protein_target DOUBLE PRECISION NOT NULL DEFAULT 90.0 CHECK (daily_protein_target >= 0),
    units TEXT NOT NULL DEFAULT 'metric' CHECK (units IN ('metric', 'imperial')),
    voice_enabled INTEGER NOT NULL DEFAULT 1,
    notes TEXT NOT NULL DEFAULT '',
    age INTEGER,
    height_cm DOUBLE PRECISION,
    weight_kg DOUBLE PRECISION,
    preferred_exercises TEXT NOT NULL DEFAULT '["squat","surya_namaskar"]',
    available_equipment TEXT NOT NULL DEFAULT '["bodyweight"]',
    preferred_days TEXT NOT NULL DEFAULT '["Mon","Wed","Fri"]',
    limitations TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT (to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS'))
);

CREATE TABLE IF NOT EXISTS workout_sessions (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    exercise_name TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type IN ('webcam', 'upload')),
    started_at TEXT NOT NULL DEFAULT (to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS')),
    ended_at TEXT,
    duration_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (duration_seconds >= 0),
    capture_fps DOUBLE PRECISION,
    total_reps INTEGER NOT NULL DEFAULT 0 CHECK (total_reps >= 0),
    fsm_valid_reps INTEGER NOT NULL DEFAULT 0 CHECK (fsm_valid_reps >= 0),
    ml_scored_reps INTEGER NOT NULL DEFAULT 0 CHECK (ml_scored_reps >= 0),
    avg_ml_prob_good DOUBLE PRECISION,
    model_key TEXT,
    model_version TEXT,
    fps_mismatch_warning INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_workout_sessions_user_started ON workout_sessions(user_id, started_at DESC);

CREATE TABLE IF NOT EXISTS workout_reps (
    id SERIAL PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES workout_sessions(id) ON DELETE CASCADE,
    rep_number INTEGER NOT NULL CHECK (rep_number >= 1),
    start_frame INTEGER,
    inflection_frame INTEGER,
    end_frame INTEGER,
    min_knee_angle DOUBLE PRECISION,
    depth_quality TEXT,
    duration_seconds DOUBLE PRECISION CHECK (duration_seconds >= 0),
    max_torso_incline DOUBLE PRECISION,
    min_valgus_ratio DOUBLE PRECISION,
    fsm_warnings_json TEXT NOT NULL DEFAULT '[]',
    ml_status TEXT NOT NULL DEFAULT 'unavailable'
        CHECK (ml_status IN ('scored', 'insufficient_landmarks', 'unavailable')),
    ml_reason TEXT,
    ml_prob_good DOUBLE PRECISION,
    ml_label TEXT CHECK (ml_label IS NULL OR ml_label IN ('good', 'bad')),
    ml_confidence_flag TEXT CHECK (ml_confidence_flag IS NULL OR ml_confidence_flag IN ('normal', 'low_confidence')),
    ml_model_key TEXT,
    features_json TEXT,
    created_at TEXT NOT NULL DEFAULT (to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS')),
    UNIQUE (session_id, rep_number)
);
CREATE INDEX IF NOT EXISTS idx_workout_reps_session ON workout_reps(session_id, rep_number);

CREATE TABLE IF NOT EXISTS nutrition_logs (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    meal_name TEXT NOT NULL,
    meal_date TEXT NOT NULL,
    meal_type TEXT NOT NULL DEFAULT 'snack',
    quantity TEXT NOT NULL DEFAULT '1 serving',
    calories DOUBLE PRECISION NOT NULL CHECK (calories >= 0),
    protein_g DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (protein_g >= 0),
    carbs_g DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (carbs_g >= 0),
    fat_g DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (fat_g >= 0),
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS'))
);
CREATE INDEX IF NOT EXISTS idx_nutrition_user_date ON nutrition_logs(user_id, meal_date DESC);

CREATE TABLE IF NOT EXISTS rehab_programs (
    id SERIAL PRIMARY KEY,
    slug TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    difficulty TEXT NOT NULL CHECK (difficulty IN ('Beginner', 'Intermediate', 'Advanced')),
    duration_weeks INTEGER NOT NULL CHECK (duration_weeks >= 1),
    sessions_per_week INTEGER NOT NULL CHECK (sessions_per_week >= 1),
    target_exercise TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    plan_json TEXT NOT NULL DEFAULT '[]',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS'))
);

CREATE TABLE IF NOT EXISTS program_completions (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    program_id INTEGER NOT NULL REFERENCES rehab_programs(id) ON DELETE CASCADE,
    week_number INTEGER NOT NULL CHECK (week_number >= 1),
    completed_at TEXT NOT NULL DEFAULT (to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS')),
    notes TEXT NOT NULL DEFAULT '',
    UNIQUE (user_id, program_id, week_number)
);
CREATE INDEX IF NOT EXISTS idx_program_completions_user ON program_completions(user_id, program_id);

CREATE TABLE IF NOT EXISTS recommendations_log (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'Medium' CHECK (priority IN ('Low', 'Medium', 'High')),
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    acknowledged INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (to_char(CURRENT_TIMESTAMP AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS'))
);
CREATE INDEX IF NOT EXISTS idx_recommendations_user_created ON recommendations_log(user_id, created_at DESC);
"""


def _ensure_column(conn: Any, table: str, column: str, definition: str) -> None:
    """Safely add a missing column to an existing table without losing rows."""
    if getattr(conn, "is_postgres", False):
        pg_def = re.sub(r"\bREAL\b", "DOUBLE PRECISION", definition)
        cols = {
            str(r["column_name"])
            for r in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = ?",
                (table,),
            ).fetchall()
        }
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {pg_def}")
    else:
        cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _migrate_schema(conn: Any) -> None:
    """Apply idempotent Blueprint Batch 1 column migrations for existing databases."""
    _ensure_column(conn, "user_profiles", "age", "INTEGER")
    _ensure_column(conn, "user_profiles", "height_cm", "REAL")
    _ensure_column(conn, "user_profiles", "weight_kg", "REAL")
    _ensure_column(
        conn,
        "user_profiles",
        "preferred_exercises",
        "TEXT NOT NULL DEFAULT '[\"squat\",\"surya_namaskar\"]'",
    )
    _ensure_column(
        conn,
        "user_profiles",
        "available_equipment",
        "TEXT NOT NULL DEFAULT '[\"bodyweight\"]'",
    )
    _ensure_column(
        conn,
        "user_profiles",
        "preferred_days",
        "TEXT NOT NULL DEFAULT '[\"Mon\",\"Wed\",\"Fri\"]'",
    )
    _ensure_column(conn, "user_profiles", "limitations", "TEXT NOT NULL DEFAULT ''")

    _ensure_column(conn, "nutrition_logs", "meal_type", "TEXT NOT NULL DEFAULT 'snack'")
    _ensure_column(conn, "nutrition_logs", "quantity", "TEXT NOT NULL DEFAULT '1 serving'")


def init_db(db_path: Optional[str] = None, seed_programs: bool = True) -> None:
    """Create all 9 tables, indexes, safe migrations, and optional default rehab programs."""
    pg_url = get_database_url(db_path)
    using_pg = pg_url is not None
    target = get_db_path(db_path)
    existed = True if using_pg else Path(target).exists()

    if not using_pg and os.environ.get("RENDER") and not os.environ.get("AYUSETU_APP_DB_PATH"):
        logger.warning(
            "Running on Render without DATABASE_URL or AYUSETU_APP_DB_PATH: SQLite DB at %s "
            "is on an ephemeral filesystem and will reset on redeploys/restarts.",
            target,
        )

    with open_db(db_path) as conn:
        conn.executescript(PG_SCHEMA_SQL if using_pg else SCHEMA_SQL)
        _migrate_schema(conn)
        if seed_programs:
            for prog in DEFAULT_REHAB_PROGRAMS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO rehab_programs
                        (slug, title, category, difficulty, duration_weeks,
                         sessions_per_week, target_exercise, description, plan_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        prog["slug"],
                        prog["title"],
                        prog["category"],
                        prog["difficulty"],
                        prog["duration_weeks"],
                        prog["sessions_per_week"],
                        prog["target_exercise"],
                        prog["description"],
                        prog["plan_json"],
                    ),
                )
        conn.commit()
        user_count = int(conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()["cnt"])
    logger.info(
        "Initialized %s DB at %s (existed=%s, users=%d)",
        "PostgreSQL" if using_pg else "SQLite",
        target,
        existed,
        user_count,
    )


def list_tables(db_path: Optional[str] = None) -> List[str]:
    """Return sorted list of user-defined tables in the database."""
    with open_db(db_path) as conn:
        if getattr(conn, "is_postgres", False):
            rows = conn.execute(
                "SELECT table_name AS name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' "
                "ORDER BY table_name"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
    return [str(r["name"]) for r in rows]


def create_workout_session(
    user_id: int,
    exercise_name: str,
    source_type: str,
    capture_fps: Optional[float] = None,
    model_key: Optional[str] = None,
    model_version: Optional[str] = MODEL_VERSION,
    fps_mismatch_warning: bool = False,
    notes: str = "",
    db_path: Optional[str] = None,
) -> int:
    """Insert a new workout session and return its row ID."""
    if source_type not in VALID_SOURCE_TYPES:
        raise ValueError(f"Invalid source_type: {source_type}")
    with open_db(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO workout_sessions
                (user_id, exercise_name, source_type, capture_fps,
                 model_key, model_version, fps_mismatch_warning, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                exercise_name,
                source_type,
                capture_fps,
                model_key,
                model_version,
                int(fps_mismatch_warning),
                notes,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def add_workout_rep(
    session_id: int,
    rep_number: int,
    *,
    start_frame: Optional[int] = None,
    inflection_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    min_knee_angle: Optional[float] = None,
    depth_quality: Optional[str] = None,
    duration_seconds: Optional[float] = None,
    max_torso_incline: Optional[float] = None,
    min_valgus_ratio: Optional[float] = None,
    fsm_warnings: Optional[List[str]] = None,
    ml_status: str = "unavailable",
    ml_reason: Optional[str] = None,
    ml_prob_good: Optional[float] = None,
    ml_label: Optional[str] = None,
    ml_confidence_flag: Optional[str] = None,
    ml_model_key: Optional[str] = None,
    features: Optional[Dict[str, Any]] = None,
    db_path: Optional[str] = None,
) -> int:
    """Insert a completed rep record linked to a workout session."""
    if ml_status not in VALID_ML_STATUSES:
        raise ValueError(f"Invalid ml_status: {ml_status}")
    with open_db(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO workout_reps
                (session_id, rep_number, start_frame, inflection_frame, end_frame,
                 min_knee_angle, depth_quality, duration_seconds, max_torso_incline,
                 min_valgus_ratio, fsm_warnings_json, ml_status, ml_reason,
                 ml_prob_good, ml_label, ml_confidence_flag, ml_model_key, features_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                rep_number,
                start_frame,
                inflection_frame,
                end_frame,
                min_knee_angle,
                depth_quality,
                duration_seconds,
                max_torso_incline,
                min_valgus_ratio,
                json.dumps(fsm_warnings or []),
                ml_status,
                ml_reason,
                ml_prob_good,
                ml_label,
                ml_confidence_flag,
                ml_model_key,
                json.dumps(features) if features is not None else None,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_session_reps(session_id: int, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Fetch all reps belonging to a session ordered by rep_number."""
    with open_db(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM workout_reps WHERE session_id = ? ORDER BY rep_number ASC",
            (session_id,),
        ).fetchall()
    return [dict(r) for r in rows]
