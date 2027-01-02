"""Authenticated platform APIs: dashboard, profile, sessions, programs, nutrition, recommendations."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field

from backend.config import RESEARCH_DISCLAIMER, SESSION_COOKIE_NAME
from backend.database import (
    VALID_DAYS,
    VALID_EQUIPMENT,
    VALID_EXERCISES,
    VALID_EXPERIENCE_LEVELS,
    VALID_GOALS,
    VALID_MEAL_TYPES,
    get_session_reps,
    open_db,
)
from backend.deps import get_current_user, get_db_path

router = APIRouter(prefix="/api", tags=["platform"])

NUTRITION_DISCLAIMER = (
    "General wellness nutrition tracking only — NOT medical nutrition therapy "
    "or individualized dietary advice. Consult a qualified clinician or dietitian."
)


def _parse_json_list(raw: Any, fallback: Optional[List[str]] = None) -> List[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
    return list(fallback or [])


def _serialize_profile(row: Any) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    d = dict(row)
    d["preferred_exercises"] = _parse_json_list(d.get("preferred_exercises"), ["squat", "surya_namaskar"])
    d["available_equipment"] = _parse_json_list(d.get("available_equipment"), ["bodyweight"])
    d["preferred_days"] = _parse_json_list(d.get("preferred_days"), ["Mon", "Wed", "Fri"])
    d["limitations"] = str(d.get("limitations") or "")
    return d


class ProfileUpdatePayload(BaseModel):
    goal: str = Field(..., max_length=100)
    experience_level: str = Field(..., max_length=40)
    target_weekly_workouts: int = Field(..., ge=1, le=14)
    daily_calorie_target: int = Field(..., ge=800, le=10000)
    daily_protein_target: float = Field(..., ge=0, le=500)
    units: str = Field(default="metric", pattern="^(metric|imperial)$")
    voice_enabled: bool = True
    notes: str = Field(default="", max_length=1000)
    age: Optional[int] = Field(default=None, ge=10, le=110)
    height_cm: Optional[float] = Field(default=None, ge=80, le=260)
    weight_kg: Optional[float] = Field(default=None, ge=20, le=350)
    preferred_exercises: Optional[List[str]] = None
    available_equipment: Optional[List[str]] = None
    preferred_days: Optional[List[str]] = None
    limitations: str = Field(default="", max_length=1000)


class SessionNotesPayload(BaseModel):
    notes: str = Field(default="", max_length=1000)


class ProgramCompletePayload(BaseModel):
    week_number: int = Field(..., ge=1, le=52)
    notes: str = Field(default="", max_length=500)


class NutritionCreatePayload(BaseModel):
    meal_name: str = Field(..., min_length=1, max_length=160)
    meal_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    meal_type: str = Field(default="snack", max_length=20)
    quantity: str = Field(default="1 serving", min_length=1, max_length=80)
    calories: float = Field(..., ge=0, le=10000)
    protein_g: float = Field(default=0.0, ge=0, le=500)
    carbs_g: float = Field(default=0.0, ge=0, le=1000)
    fat_g: float = Field(default=0.0, ge=0, le=500)
    notes: str = Field(default="", max_length=500)


def _detect_limitation_flags(limitations_text: str) -> Dict[str, bool]:
    txt = (limitations_text or "").lower()
    return {
        "knee": any(k in txt for k in ("knee", "acl", "meniscus", "patella")),
        "back": any(k in txt for k in ("back", "spine", "lumbar", "disc", "sciatica")),
        "shoulder_wrist": any(k in txt for k in ("shoulder", "rotator", "wrist", "elbow", "carpal")),
        "hip_ankle": any(k in txt for k in ("hip", "ankle", "achilles")),
    }


def _generate_recommendations_by_mode(
    conn, user_id: int, mode: str = "quality_aware"
) -> List[Dict[str, Any]]:
    """Deterministic, explainable recommendation generator supporting Experiment E7.

    Modes:
    - `goals_only`: strictly profile metadata (goal, level, equipment, preferred exercises, limitations).
    - `quality_aware`: combines profile + 7-day consistency + squat ML/FSM quality + nutrition log state.
    """
    prof = conn.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user_id,)).fetchone()
    if prof is None:
        return []

    recs: List[Dict[str, Any]] = []
    goal = str(prof["goal"])
    exp = str(prof["experience_level"])
    target = int(prof["target_weekly_workouts"])
    equipment = _parse_json_list(prof["available_equipment"], ["bodyweight"])
    preferred = _parse_json_list(prof["preferred_exercises"], ["squat", "surya_namaskar"])
    limitations = str(prof["limitations"] or "").strip()
    lim_flags = _detect_limitation_flags(limitations)

    # ---- Profile & safety-aware baseline guidance (included in both modes) ----
    if limitations:
        avoid_list: List[str] = []
        alt_list: List[str] = []
        if lim_flags["knee"]:
            avoid_list.append("deep squats or long split lunges")
            alt_list.append("chair-assisted box squats within pain-free range")
        if lim_flags["back"]:
            avoid_list.append("deep unsupported forward folds (Hastapadasana)")
            alt_list.append("wall posture drills and gentle hip hinges")
        if lim_flags["shoulder_wrist"]:
            avoid_list.append("floor push-ups or plank holds (Dandasana)")
            alt_list.append("lower-body control work and standing breathing flows")
        if lim_flags["hip_ankle"]:
            avoid_list.append("deep bottom-pause squats or narrow lunges")
            alt_list.append("supported partial-range mobility work")

        avoid_msg = "; ".join(avoid_list) if avoid_list else "movements that provoke pain"
        alt_msg = "; ".join(alt_list) if alt_list else "low-impact, pain-free alternatives"
        recs.append(
            {
                "category": "Safety & Limitations",
                "priority": "High",
                "title": "Adapt exercises around your listed limitations",
                "message": f"Avoid {avoid_msg}. Favor {alt_msg}, and stop immediately if discomfort appears.",
                "rationale": f"Triggered because your profile lists limitations: '{limitations}'.",
            }
        )

    # Goal + equipment aligned exercise suggestion (respecting limitations)
    safe_candidates = [e for e in preferred if not (
        (lim_flags["knee"] and e in {"squat", "lunges", "jumping_jacks"})
        or (lim_flags["shoulder_wrist"] and e in {"pushups", "plank", "surya_namaskar"})
    )]
    if not safe_candidates:
        safe_candidates = [
            e
            for e in ("surya_namaskar", "squat", "bicep_curls", "pushups", "lunges", "plank", "jumping_jacks")
            if not (
                (lim_flags["knee"] and e in {"squat", "lunges", "jumping_jacks"})
                or (lim_flags["shoulder_wrist"] and e in {"pushups", "plank", "surya_namaskar"})
            )
        ]
    suggested_ex = ", ".join(x.replace("_", " ").title() for x in safe_candidates[:2]) or "gentle mobility"
    equip_note = ", ".join(e.replace("_", " ") for e in equipment) or "bodyweight"
    recs.append(
        {
            "category": "Goal Plan",
            "priority": "Medium",
            "title": f"Weekly {goal} focus ({exp})",
            "message": f"Target {target} session(s)/week emphasizing {suggested_ex} using your available equipment ({equip_note}).",
            "rationale": f"Generated from profile goal '{goal}', experience '{exp}', equipment, and limitation filters.",
        }
    )

    if goal == "Rehabilitation & Joint Mobility":
        recs.append(
            {
                "category": "Rehab Pacing",
                "priority": "Medium",
                "title": "Prioritize pain-free range over depth",
                "message": "Stop immediately if you feel sharp joint pain. Use controlled 3-second descents and rest days between sessions.",
                "rationale": "Triggered because your active profile goal is 'Rehabilitation & Joint Mobility'.",
            }
        )

    if mode == "goals_only":
        return recs

    # ---- Quality-Aware Signals (history + squat ML/FSM + nutrition) ----
    today_str = date.today().isoformat()
    week_ago = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")

    week_workouts = conn.execute(
        "SELECT COUNT(*) AS cnt, COALESCE(SUM(total_reps), 0) AS reps "
        "FROM workout_sessions WHERE user_id = ? AND started_at >= ?",
        (user_id, week_ago),
    ).fetchone()
    cnt = int(week_workouts["cnt"])

    if cnt == 0:
        recs.append(
            {
                "category": "Consistency",
                "priority": "High",
                "title": "Start your first tracked session this week",
                "message": f"Complete a short session of {suggested_ex} to establish a movement baseline.",
                "rationale": "Triggered because 0 workout sessions were logged in the past 7 days.",
            }
        )
    elif cnt < target:
        recs.append(
            {
                "category": "Consistency",
                "priority": "Medium",
                "title": f"{target - cnt} session(s) left for your weekly goal",
                "message": f"You completed {cnt}/{target} sessions in the last 7 days. Schedule a light session to stay on track.",
                "rationale": f"Triggered because 7-day session count ({cnt}) is below profile target ({target}).",
            }
        )

    # Squat-only ML & FSM quality trends (avoid contaminating with Surya/Lunge/Push-up cues)
    warn_rows = conn.execute(
        """
        SELECT r.fsm_warnings_json, r.ml_confidence_flag, r.ml_status, r.ml_prob_good
        FROM workout_reps r
        JOIN workout_sessions s ON s.id = r.session_id
        WHERE s.user_id = ? AND s.exercise_name = 'squat'
        ORDER BY r.created_at DESC
        LIMIT 30
        """,
        (user_id,),
    ).fetchall()
    warn_counts: Dict[str, int] = {}
    low_conf = 0
    abstained = 0
    scored_probs: List[float] = []
    for wr in warn_rows:
        for w in json.loads(wr["fsm_warnings_json"] or "[]"):
            warn_counts[w] = warn_counts.get(w, 0) + 1
        if wr["ml_confidence_flag"] == "low_confidence":
            low_conf += 1
        if wr["ml_status"] == "insufficient_landmarks":
            abstained += 1
        elif wr["ml_status"] == "scored" and wr["ml_prob_good"] is not None:
            scored_probs.append(float(wr["ml_prob_good"]))

    if warn_counts and not lim_flags["knee"]:
        top_warn, top_cnt = max(warn_counts.items(), key=lambda kv: kv[1])
        recs.append(
            {
                "category": "Movement Form",
                "priority": "High" if top_cnt >= 3 else "Medium",
                "title": f"Focus cue: {top_warn}",
                "message": f"Recent squat reps frequently triggered '{top_warn}'. Slow your descent and keep a steady front-facing camera angle.",
                "rationale": f"Triggered because '{top_warn}' appeared in {top_cnt} of your last {len(warn_rows)} tracked squat reps.",
            }
        )

    if scored_probs:
        avg_p = sum(scored_probs) / len(scored_probs)
        if avg_p < 0.50:
            recs.append(
                {
                    "category": "ML Quality Trend",
                    "priority": "High",
                    "title": "Slow down squat tempo for cleaner form scores",
                    "message": (
                        f"Your recent {len(scored_probs)} scored squat rep(s) averaged p_good={avg_p:.2f} "
                        "(exploratory weak-label metric). Try paused bodyweight reps focusing on knee tracking."
                    ),
                    "rationale": f"Triggered because mean recent squat ML p_good ({avg_p:.2f}) is below 0.50.",
                }
            )

    if abstained >= 2 or low_conf >= 3:
        recs.append(
            {
                "category": "Capture Quality",
                "priority": "Low",
                "title": "Improve camera framing for reliable scoring",
                "message": "Step back for full head-to-ankle visibility and use bright even frontal lighting.",
                "rationale": (
                    f"Triggered because recent squat reps had {abstained} abstention(s) "
                    f"(insufficient landmarks) and {low_conf} low-confidence estimate(s)."
                ),
            }
        )

    # Check today's nutrition availability & protein target
    nut = conn.execute(
        "SELECT COUNT(*) AS cnt, COALESCE(SUM(calories), 0) AS cal, COALESCE(SUM(protein_g), 0) AS pro "
        "FROM nutrition_logs WHERE user_id = ? AND meal_date = ?",
        (user_id, today_str),
    ).fetchone()
    if int(nut["cnt"]) == 0:
        recs.append(
            {
                "category": "Nutrition (General Wellness)",
                "priority": "Low",
                "title": "Log today's meals for wellness tracking",
                "message": "No meals are logged for today yet. Add breakfast, lunch, or snacks to track daily intake.",
                "rationale": f"Triggered because 0 nutrition entries were found for {today_str}.",
            }
        )
    elif float(nut["cal"]) > 0 and float(nut["pro"]) < float(prof["daily_protein_target"]) * 0.7:
        recs.append(
            {
                "category": "Nutrition (General Wellness)",
                "priority": "Low",
                "title": "Protein intake below daily wellness target",
                "message": f"Logged {float(nut['pro']):.0f}g vs. your {float(prof['daily_protein_target']):.0f}g general wellness goal today.",
                "rationale": "Triggered because today's logged protein is below 70% of your profile target.",
            }
        )

    return recs


def _generate_explainable_recommendations(conn, user_id: int) -> List[Dict[str, Any]]:
    return _generate_recommendations_by_mode(conn, user_id, mode="quality_aware")


@router.get("/dashboard")
def get_dashboard(
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    today_str = date.today().isoformat()
    week_ago = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")

    with open_db(get_db_path(request)) as conn:
        prof = conn.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user["id"],)).fetchone()
        totals = conn.execute(
            """
            SELECT COUNT(*) AS total_sessions,
                   COALESCE(SUM(total_reps), 0) AS total_reps,
                   AVG(avg_ml_prob_good) AS avg_prob
            FROM workout_sessions WHERE user_id = ?
            """,
            (user["id"],),
        ).fetchone()
        week_cnt = conn.execute(
            "SELECT COUNT(*) AS cnt FROM workout_sessions WHERE user_id = ? AND started_at >= ?",
            (user["id"], week_ago),
        ).fetchone()["cnt"]
        recent = conn.execute(
            """
            SELECT id, exercise_name, source_type, started_at, duration_seconds,
                   total_reps, fsm_valid_reps, ml_scored_reps, avg_ml_prob_good,
                   model_key, fps_mismatch_warning
            FROM workout_sessions
            WHERE user_id = ?
            ORDER BY started_at DESC, id DESC
            LIMIT 6
            """,
            (user["id"],),
        ).fetchall()
        nut_today = conn.execute(
            """
            SELECT COALESCE(SUM(calories), 0) AS calories,
                   COALESCE(SUM(protein_g), 0) AS protein_g,
                   COALESCE(SUM(carbs_g), 0) AS carbs_g,
                   COALESCE(SUM(fat_g), 0) AS fat_g
            FROM nutrition_logs WHERE user_id = ? AND meal_date = ?
            """,
            (user["id"], today_str),
        ).fetchone()
        prog_done = conn.execute(
            "SELECT COUNT(*) AS cnt FROM program_completions WHERE user_id = ?",
            (user["id"],),
        ).fetchone()["cnt"]
        recs = _generate_explainable_recommendations(conn, user["id"])

    return {
        "user": user,
        "profile": _serialize_profile(prof),
        "kpis": {
            "total_sessions": int(totals["total_sessions"]),
            "total_reps": int(totals["total_reps"]),
            "weekly_sessions": int(week_cnt),
            "target_weekly_workouts": int(prof["target_weekly_workouts"]) if prof else 4,
            "avg_ml_prob_good": round(float(totals["avg_prob"]), 4) if totals["avg_prob"] is not None else None,
            "program_weeks_completed": int(prog_done),
        },
        "nutrition_today": {
            "date": today_str,
            "calories": round(float(nut_today["calories"]), 1),
            "protein_g": round(float(nut_today["protein_g"]), 1),
            "carbs_g": round(float(nut_today["carbs_g"]), 1),
            "fat_g": round(float(nut_today["fat_g"]), 1),
        },
        "recent_sessions": [dict(r) for r in recent],
        "top_recommendations": recs[:3],
        "research_disclaimer": RESEARCH_DISCLAIMER,
    }


@router.get("/profile")
def get_profile(request: Request, user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        row = conn.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user["id"],)).fetchone()
    return {
        "profile": _serialize_profile(row),
        "valid_goals": VALID_GOALS,
        "valid_experience_levels": VALID_EXPERIENCE_LEVELS,
        "valid_exercises": VALID_EXERCISES,
        "valid_equipment": VALID_EQUIPMENT,
        "valid_days": VALID_DAYS,
    }


@router.put("/profile")
def update_profile(
    payload: ProfileUpdatePayload,
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    if payload.goal not in VALID_GOALS:
        raise HTTPException(status_code=400, detail=f"Invalid goal. Allowed: {VALID_GOALS}")
    if payload.experience_level not in VALID_EXPERIENCE_LEVELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid experience_level. Allowed: {VALID_EXPERIENCE_LEVELS}",
        )

    pref_clean = [e for e in (payload.preferred_exercises or ["squat", "surya_namaskar"]) if e in VALID_EXERCISES]
    equip_clean = [e for e in (payload.available_equipment or ["bodyweight"]) if e in VALID_EQUIPMENT]
    days_clean = [d for d in (payload.preferred_days or ["Mon", "Wed", "Fri"]) if d in VALID_DAYS]
    if not days_clean:
        days_clean = ["Mon", "Wed", "Fri"]
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with open_db(get_db_path(request)) as conn:
        conn.execute(
            """
            UPDATE user_profiles
            SET goal = ?, experience_level = ?, target_weekly_workouts = ?,
                daily_calorie_target = ?, daily_protein_target = ?,
                units = ?, voice_enabled = ?, notes = ?,
                age = ?, height_cm = ?, weight_kg = ?,
                preferred_exercises = ?, available_equipment = ?, preferred_days = ?, limitations = ?,
                updated_at = ?
            WHERE user_id = ?
            """,
            (
                payload.goal,
                payload.experience_level,
                payload.target_weekly_workouts,
                payload.daily_calorie_target,
                payload.daily_protein_target,
                payload.units,
                int(payload.voice_enabled),
                payload.notes,
                payload.age,
                payload.height_cm,
                payload.weight_kg,
                json.dumps(pref_clean),
                json.dumps(equip_clean),
                json.dumps(days_clean),
                payload.limitations.strip(),
                now_str,
                user["id"],
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user["id"],)).fetchone()
    return {"profile": _serialize_profile(row)}


@router.get("/sessions")
def list_sessions(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        rows = conn.execute(
            """
            SELECT id, exercise_name, source_type, started_at, ended_at,
                   duration_seconds, capture_fps, total_reps, fsm_valid_reps,
                   ml_scored_reps, avg_ml_prob_good, model_key, model_version,
                   fps_mismatch_warning, notes
            FROM workout_sessions
            WHERE user_id = ?
            ORDER BY started_at DESC, id DESC
            LIMIT ?
            """,
            (user["id"], limit),
        ).fetchall()
    return {"sessions": [dict(r) for r in rows], "disclaimer": RESEARCH_DISCLAIMER}


@router.get("/sessions/{session_id}")
def get_session_detail(
    session_id: int,
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    db_path = get_db_path(request)
    with open_db(db_path) as conn:
        sess = conn.execute(
            "SELECT * FROM workout_sessions WHERE id = ? AND user_id = ?",
            (session_id, user["id"]),
        ).fetchone()
    if sess is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
    reps = get_session_reps(session_id, db_path=db_path)
    for r in reps:
        r["fsm_warnings"] = json.loads(r.pop("fsm_warnings_json", "[]") or "[]")
        feat_raw = r.pop("features_json", None)
        r["features"] = json.loads(feat_raw) if feat_raw else None
    return {"session": dict(sess), "reps": reps, "disclaimer": RESEARCH_DISCLAIMER}


@router.patch("/sessions/{session_id}/notes")
def update_session_notes(
    session_id: int,
    payload: SessionNotesPayload,
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        cur = conn.execute(
            "UPDATE workout_sessions SET notes = ? WHERE id = ? AND user_id = ?",
            (payload.notes.strip(), session_id, user["id"]),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
        row = conn.execute(
            "SELECT id, notes FROM workout_sessions WHERE id = ? AND user_id = ?",
            (session_id, user["id"]),
        ).fetchone()
    return {"session_id": int(row["id"]), "notes": str(row["notes"])}


@router.delete("/sessions")
def clear_workout_history(
    request: Request,
    confirm: bool = Query(default=False),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    if not confirm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Pass confirm=true to clear all workout history.",
        )
    with open_db(get_db_path(request)) as conn:
        cur = conn.execute("DELETE FROM workout_sessions WHERE user_id = ?", (user["id"],))
        conn.commit()
    return {"cleared": True, "deleted_sessions": int(cur.rowcount)}


@router.delete("/account")
def delete_account(
    request: Request,
    response: Response,
    confirm: bool = Query(default=False),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    if not confirm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Pass confirm=true to permanently delete your account and all data.",
        )
    with open_db(get_db_path(request)) as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (user["id"],))
        conn.commit()
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/", samesite="lax")
    return {"deleted": True, "user_id": user["id"]}


@router.get("/planner/weekly")
def get_weekly_planner(
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    today = date.today()
    monday = today - timedelta(days=today.weekday())
    week_start_str = monday.isoformat()
    week_end_str = (monday + timedelta(days=6)).isoformat()

    with open_db(get_db_path(request)) as conn:
        prof = conn.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user["id"],)).fetchone()
        rows = conn.execute(
            """
            SELECT substr(started_at, 1, 10) AS d, exercise_name, COUNT(*) AS cnt
            FROM workout_sessions
            WHERE user_id = ? AND substr(started_at, 1, 10) BETWEEN ? AND ?
            GROUP BY d, exercise_name
            """,
            (user["id"], week_start_str, week_end_str),
        ).fetchall()

    p = _serialize_profile(prof) or {}
    preferred_days = p.get("preferred_days") or ["Mon", "Wed", "Fri"]
    preferred_ex = p.get("preferred_exercises") or ["squat", "surya_namaskar"]
    lim_flags = _detect_limitation_flags(p.get("limitations") or "")
    target_weekly = int(p.get("target_weekly_workouts") or 4)
    goal = str(p.get("goal") or "General Fitness & Posture")

    # Avoid assigning exercises conflicting with listed limitations
    safe_ex = [
        e
        for e in preferred_ex
        if not (
            (lim_flags["knee"] and e in {"squat", "lunges", "jumping_jacks"})
            or (lim_flags["shoulder_wrist"] and e in {"pushups", "plank", "surya_namaskar"})
        )
    ] or ["surya_namaskar"]

    by_day: Dict[str, List[Dict[str, Any]]] = {}
    completed_total = 0
    for r in rows:
        by_day.setdefault(str(r["d"]), []).append(
            {"exercise_name": str(r["exercise_name"]), "sessions": int(r["cnt"])}
        )
        completed_total += int(r["cnt"])

    schedule = []
    pref_idx = 0
    for offset, day_name in enumerate(VALID_DAYS):
        d = monday + timedelta(days=offset)
        d_str = d.isoformat()
        logged = by_day.get(d_str, [])
        is_planned = day_name in preferred_days

        if logged:
            st = "completed"
            planned_ex = logged[0]["exercise_name"]
        elif is_planned:
            planned_ex = safe_ex[pref_idx % len(safe_ex)]
            pref_idx += 1
            st = "missed" if d < today else "pending"
        else:
            planned_ex = None
            st = "rest"

        schedule.append(
            {
                "day": day_name,
                "date": d_str,
                "status": st,
                "is_today": d == today,
                "planned_exercise": planned_ex,
                "logged_sessions": logged,
            }
        )

    rationale = (
        f"Planned around your '{goal}' goal ({target_weekly} sessions/week target), "
        f"preferred days ({', '.join(preferred_days)}), and limitation filters."
    )
    return {
        "week_start": week_start_str,
        "week_end": week_end_str,
        "target_weekly_workouts": target_weekly,
        "completed_sessions": completed_total,
        "preferred_days": preferred_days,
        "preferred_exercises": preferred_ex,
        "rationale": rationale,
        "schedule": schedule,
    }


@router.delete("/sessions/{session_id}")
def delete_session(
    session_id: int,
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        cur = conn.execute(
            "DELETE FROM workout_sessions WHERE id = ? AND user_id = ?",
            (session_id, user["id"]),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
    return {"deleted": True, "session_id": session_id}


@router.get("/programs")
def list_programs(
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        progs = conn.execute(
            "SELECT * FROM rehab_programs WHERE is_active = 1 ORDER BY id ASC"
        ).fetchall()
        done_rows = conn.execute(
            "SELECT program_id, week_number, completed_at, notes FROM program_completions WHERE user_id = ?",
            (user["id"],),
        ).fetchall()

    done_map: Dict[int, List[Dict[str, Any]]] = {}
    for dr in done_rows:
        done_map.setdefault(int(dr["program_id"]), []).append(
            {
                "week_number": int(dr["week_number"]),
                "completed_at": str(dr["completed_at"]),
                "notes": str(dr["notes"]),
            }
        )

    out = []
    for p in progs:
        d = dict(p)
        d["plan"] = json.loads(d.pop("plan_json", "[]") or "[]")
        d["completed_weeks"] = sorted(
            done_map.get(int(p["id"]), []), key=lambda x: x["week_number"]
        )
        out.append(d)
    return {"programs": out}


@router.post("/programs/{program_id}/complete")
def complete_program_week(
    program_id: int,
    payload: ProgramCompletePayload,
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        prog = conn.execute(
            "SELECT id, duration_weeks FROM rehab_programs WHERE id = ? AND is_active = 1",
            (program_id,),
        ).fetchone()
        if prog is None:
            raise HTTPException(status_code=404, detail="Program not found.")
        if payload.week_number > int(prog["duration_weeks"]):
            raise HTTPException(
                status_code=400,
                detail=f"week_number exceeds program duration ({prog['duration_weeks']} weeks).",
            )
        conn.execute(
            """
            INSERT INTO program_completions (user_id, program_id, week_number, notes)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, program_id, week_number)
            DO UPDATE SET notes = excluded.notes, completed_at = datetime('now', 'utc')
            """,
            (user["id"], program_id, payload.week_number, payload.notes),
        )
        conn.commit()
    return {"program_id": program_id, "week_number": payload.week_number, "completed": True}


@router.get("/nutrition")
def list_nutrition(
    request: Request,
    meal_date: Optional[str] = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        if meal_date:
            rows = conn.execute(
                "SELECT * FROM nutrition_logs WHERE user_id = ? AND meal_date = ? ORDER BY id DESC",
                (user["id"], meal_date),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM nutrition_logs WHERE user_id = ? ORDER BY meal_date DESC, id DESC LIMIT 100",
                (user["id"],),
            ).fetchall()
    logs = [dict(r) for r in rows]
    totals = {
        "calories": round(sum(float(r["calories"]) for r in logs), 1),
        "protein_g": round(sum(float(r["protein_g"]) for r in logs), 1),
        "carbs_g": round(sum(float(r["carbs_g"]) for r in logs), 1),
        "fat_g": round(sum(float(r["fat_g"]) for r in logs), 1),
    }
    by_meal_type = {mt: 0.0 for mt in VALID_MEAL_TYPES}
    for r in logs:
        mt = str(r.get("meal_type") or "snack").lower()
        if mt not in by_meal_type:
            mt = "snack"
        by_meal_type[mt] = round(by_meal_type[mt] + float(r["calories"]), 1)
    return {
        "logs": logs,
        "totals": totals,
        "by_meal_type": by_meal_type,
        "valid_meal_types": VALID_MEAL_TYPES,
        "disclaimer": NUTRITION_DISCLAIMER,
    }


@router.get("/nutrition/history")
def nutrition_history(
    request: Request,
    days: int = Query(default=7, ge=1, le=90),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    cutoff = (date.today() - timedelta(days=days - 1)).isoformat()
    with open_db(get_db_path(request)) as conn:
        rows = conn.execute(
            """
            SELECT meal_date,
                   COUNT(*) AS entries,
                   COALESCE(SUM(calories), 0) AS calories,
                   COALESCE(SUM(protein_g), 0) AS protein_g,
                   COALESCE(SUM(carbs_g), 0) AS carbs_g,
                   COALESCE(SUM(fat_g), 0) AS fat_g
            FROM nutrition_logs
            WHERE user_id = ? AND meal_date >= ?
            GROUP BY meal_date
            ORDER BY meal_date DESC
            """,
            (user["id"], cutoff),
        ).fetchall()
    daily = [
        {
            "meal_date": str(r["meal_date"]),
            "entries": int(r["entries"]),
            "calories": round(float(r["calories"]), 1),
            "protein_g": round(float(r["protein_g"]), 1),
            "carbs_g": round(float(r["carbs_g"]), 1),
            "fat_g": round(float(r["fat_g"]), 1),
        }
        for r in rows
    ]
    n = max(len(daily), 1)
    averages = {
        "calories": round(sum(d["calories"] for d in daily) / n, 1) if daily else 0.0,
        "protein_g": round(sum(d["protein_g"] for d in daily) / n, 1) if daily else 0.0,
        "carbs_g": round(sum(d["carbs_g"] for d in daily) / n, 1) if daily else 0.0,
        "fat_g": round(sum(d["fat_g"] for d in daily) / n, 1) if daily else 0.0,
    }
    return {
        "days": days,
        "logged_days": len(daily),
        "history": daily,
        "averages": averages,
        "disclaimer": NUTRITION_DISCLAIMER,
    }


@router.get("/nutrition/suggestions")
def nutrition_suggestions(
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    today_str = date.today().isoformat()
    with open_db(get_db_path(request)) as conn:
        prof = conn.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user["id"],)).fetchone()
        today_row = conn.execute(
            "SELECT COALESCE(SUM(calories), 0) AS cal, COALESCE(SUM(protein_g), 0) AS pro "
            "FROM nutrition_logs WHERE user_id = ? AND meal_date = ?",
            (user["id"], today_str),
        ).fetchone()
    goal = str(prof["goal"]) if prof else "General Fitness & Posture"
    cal_target = int(prof["daily_calorie_target"]) if prof else 2000
    pro_target = float(prof["daily_protein_target"]) if prof else 90.0
    rem_cal = max(0, int(round(cal_target - float(today_row["cal"]))))
    rem_pro = max(0, int(round(pro_target - float(today_row["pro"]))))

    catalog = {
        "Strength & Muscle Building": [
            {"meal_type": "breakfast", "title": "Oats with Greek yogurt & nuts", "approx_protein_g": 26, "approx_calories": 420, "reason": "High-protein complex carb start for resistance sessions."},
            {"meal_type": "lunch", "title": "Grilled paneer or chicken rice bowl", "approx_protein_g": 34, "approx_calories": 560, "reason": "Balanced protein and energy replenishment."},
            {"meal_type": "snack", "title": "Roasted chana & fruit", "approx_protein_g": 12, "approx_calories": 210, "reason": "Simple protein-fiber bridge between meals."},
            {"meal_type": "dinner", "title": "Dal khichdi with curd & sautéed greens", "approx_protein_g": 22, "approx_calories": 470, "reason": "Easy-to-digest evening recovery meal."},
        ],
        "Rehabilitation & Joint Mobility": [
            {"meal_type": "breakfast", "title": "Vegetable omelette or tofu scramble with toast", "approx_protein_g": 22, "approx_calories": 360, "reason": "Steady morning protein supports tissue maintenance."},
            {"meal_type": "lunch", "title": "Lentil soup, millet roti & mixed vegetables", "approx_protein_g": 19, "approx_calories": 430, "reason": "Light, nutrient-dense balanced lunch."},
            {"meal_type": "snack", "title": "Curd bowl with berries & flaxseed", "approx_protein_g": 11, "approx_calories": 180, "reason": "General-wellness anti-inflammatory snack option."},
            {"meal_type": "dinner", "title": "Steamed fish or chickpea salad with olive oil", "approx_protein_g": 24, "approx_calories": 410, "reason": "Moderate calories with whole-food fats and protein."},
        ],
        "Weight Management": [
            {"meal_type": "breakfast", "title": "Moong dal chilla with mint chutney", "approx_protein_g": 18, "approx_calories": 290, "reason": "High satiety per calorie."},
            {"meal_type": "lunch", "title": "High-fiber salad bowl with grilled protein", "approx_protein_g": 28, "approx_calories": 380, "reason": "Volume-rich balanced lunch under calorie budget."},
            {"meal_type": "snack", "title": "Apple slices with measured peanut butter", "approx_protein_g": 7, "approx_calories": 170, "reason": "Portion-aware afternoon snack."},
            {"meal_type": "dinner", "title": "Clear vegetable soup & grilled tofu/paneer", "approx_protein_g": 22, "approx_calories": 310, "reason": "Light protein-forward evening meal."},
        ],
    }
    defaults = [
        {"meal_type": "breakfast", "title": "Idli or poha with sambar & sprouts", "approx_protein_g": 18, "approx_calories": 380, "reason": "Balanced traditional energy and plant protein."},
        {"meal_type": "lunch", "title": "Whole-grain roti, dal, curd & sabzi", "approx_protein_g": 22, "approx_calories": 500, "reason": "Well-rounded midday macronutrient split."},
        {"meal_type": "snack", "title": "Handful of almonds & buttermilk", "approx_protein_g": 9, "approx_calories": 190, "reason": "Hydrating light snack."},
        {"meal_type": "dinner", "title": "Rajma or lentil bowl with steamed rice", "approx_protein_g": 20, "approx_calories": 440, "reason": "Comfortable whole-food evening meal."},
    ]
    suggestions = catalog.get(goal, defaults)
    return {
        "goal": goal,
        "remaining_calories_est": rem_cal,
        "remaining_protein_g_est": rem_pro,
        "suggestions": suggestions,
        "disclaimer": NUTRITION_DISCLAIMER,
    }


@router.post("/nutrition", status_code=status.HTTP_201_CREATED)
def create_nutrition(
    payload: NutritionCreatePayload,
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    mt = payload.meal_type.strip().lower()
    if mt not in VALID_MEAL_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid meal_type '{payload.meal_type}'. Allowed: {VALID_MEAL_TYPES}",
        )
    with open_db(get_db_path(request)) as conn:
        cur = conn.execute(
            """
            INSERT INTO nutrition_logs
                (user_id, meal_name, meal_date, meal_type, quantity, calories, protein_g, carbs_g, fat_g, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                payload.meal_name.strip(),
                payload.meal_date,
                mt,
                payload.quantity.strip() or "1 serving",
                payload.calories,
                payload.protein_g,
                payload.carbs_g,
                payload.fat_g,
                payload.notes,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM nutrition_logs WHERE id = ?", (int(cur.lastrowid),)).fetchone()
    return {"log": dict(row), "disclaimer": NUTRITION_DISCLAIMER}


@router.delete("/nutrition/{log_id}")
def delete_nutrition(
    log_id: int,
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        cur = conn.execute(
            "DELETE FROM nutrition_logs WHERE id = ? AND user_id = ?",
            (log_id, user["id"]),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Nutrition entry not found.")
    return {"deleted": True, "id": log_id}


@router.get("/recommendations")
def get_recommendations(
    request: Request,
    mode: str = Query(default="quality_aware", pattern="^(quality_aware|goals_only)$"),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        if mode == "goals_only":
            # Read-only comparison mode for Experiment E7 (never overwrites persisted quality-aware log)
            items = _generate_recommendations_by_mode(conn, user["id"], mode="goals_only")
            return {
                "mode": "goals_only",
                "recommendations": [
                    {**item, "acknowledged": 0} for item in items
                ],
                "disclaimer": RESEARCH_DISCLAIMER,
            }

        fresh = _generate_recommendations_by_mode(conn, user["id"], mode="quality_aware")
        # Idempotent diff sync: only insert/delete unacknowledged rows when content changes
        existing_unack = conn.execute(
            "SELECT id, category, priority, title, message, rationale FROM recommendations_log "
            "WHERE user_id = ? AND acknowledged = 0",
            (user["id"],),
        ).fetchall()
        existing_by_key = {
            (str(r["category"]), str(r["title"])): r for r in existing_unack
        }
        fresh_by_key = {(r["category"], r["title"]): r for r in fresh}

        stale_ids = [
            int(r["id"])
            for k, r in existing_by_key.items()
            if k not in fresh_by_key
            or str(r["message"]) != fresh_by_key[k]["message"]
            or str(r["rationale"]) != fresh_by_key[k]["rationale"]
            or str(r["priority"]) != fresh_by_key[k]["priority"]
        ]
        if stale_ids:
            placeholders = ",".join("?" for _ in stale_ids)
            conn.execute(
                f"DELETE FROM recommendations_log WHERE id IN ({placeholders})",
                stale_ids,
            )

        keep_keys = {
            k
            for k, r in existing_by_key.items()
            if int(r["id"]) not in set(stale_ids)
        }
        for k, r in fresh_by_key.items():
            if k not in keep_keys:
                conn.execute(
                    """
                    INSERT INTO recommendations_log (user_id, category, priority, title, message, rationale)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user["id"],
                        r["category"],
                        r["priority"],
                        r["title"],
                        r["message"],
                        r["rationale"],
                    ),
                )
        conn.commit()
        rows = conn.execute(
            "SELECT * FROM recommendations_log WHERE user_id = ? ORDER BY acknowledged ASC, id DESC LIMIT 50",
            (user["id"],),
        ).fetchall()
    return {
        "mode": "quality_aware",
        "recommendations": [dict(r) for r in rows],
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@router.post("/recommendations/{rec_id}/acknowledge")
def acknowledge_recommendation(
    rec_id: int,
    request: Request,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        cur = conn.execute(
            "UPDATE recommendations_log SET acknowledged = 1 WHERE id = ? AND user_id = ?",
            (rec_id, user["id"]),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Recommendation not found.")
    return {"id": rec_id, "acknowledged": True}
