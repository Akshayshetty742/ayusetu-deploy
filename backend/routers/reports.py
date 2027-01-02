"""Blueprint Batch 2: Summary Analytics & Downloadable PDF Report endpoints."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.config import RESEARCH_DISCLAIMER
from backend.database import open_db
from backend.deps import get_current_user, get_db_path
from backend.routers.platform import NUTRITION_DISCLAIMER

router = APIRouter(prefix="/api/reports", tags=["reports"])

SURYA_RULE_DISCLAIMER = (
    "Surya Namaskar, Push-ups, Bicep Curls, Lunges, Plank, and Jumping Jacks "
    "use rule-based geometric verifiers (NOT trained ML classifiers or clinically validated devices)."
)


def _build_report_summary(
    conn,
    user: Dict[str, Any],
    period: str,
) -> Dict[str, Any]:
    days = 7 if period == "weekly" else 30
    end_dt = date.today()
    start_dt = end_dt - timedelta(days=days - 1)
    start_ts = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")

    prof = conn.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user["id"],)).fetchone()
    goal = str(prof["goal"]) if prof else "General Fitness & Posture"
    target_weekly = int(prof["target_weekly_workouts"]) if prof else 4
    expected_sessions = target_weekly if period == "weekly" else round(target_weekly * (30 / 7))

    sessions = conn.execute(
        """
        SELECT id, exercise_name, source_type, duration_seconds, total_reps,
               fsm_valid_reps, ml_scored_reps, avg_ml_prob_good, started_at
        FROM workout_sessions
        WHERE user_id = ? AND started_at >= ?
        ORDER BY started_at DESC
        """,
        (user["id"], start_ts),
    ).fetchall()

    total_sessions = len(sessions)
    total_reps = sum(int(s["total_reps"]) for s in sessions)
    total_duration = round(sum(float(s["duration_seconds"]) for s in sessions), 1)
    avg_reps = round(total_reps / total_sessions, 1) if total_sessions else 0.0

    # Exercise-wise breakdown
    ex_map: Dict[str, Dict[str, Any]] = {}
    for s in sessions:
        ex = str(s["exercise_name"])
        rec = ex_map.setdefault(
            ex,
            {
                "exercise_name": ex,
                "sessions": 0,
                "total_reps": 0,
                "valid_reps": 0,
                "ml_scored_reps": 0,
                "_probs": [],
            },
        )
        rec["sessions"] += 1
        rec["total_reps"] += int(s["total_reps"])
        rec["valid_reps"] += int(s["fsm_valid_reps"])
        rec["ml_scored_reps"] += int(s["ml_scored_reps"])
        if s["avg_ml_prob_good"] is not None:
            rec["_probs"].append(float(s["avg_ml_prob_good"]))

    exercise_breakdown: List[Dict[str, Any]] = []
    for ex, rec in sorted(ex_map.items()):
        probs = rec.pop("_probs")
        rec["avg_ml_prob_good"] = round(sum(probs) / len(probs), 4) if probs else None
        exercise_breakdown.append(rec)

    # Squat ML & Surya detail stats
    rep_rows = conn.execute(
        """
        SELECT s.exercise_name, r.ml_status, r.ml_confidence_flag, r.ml_prob_good
        FROM workout_reps r
        JOIN workout_sessions s ON s.id = r.session_id
        WHERE s.user_id = ? AND s.started_at >= ?
        """,
        (user["id"], start_ts),
    ).fetchall()
    sq_probs = [
        float(r["ml_prob_good"])
        for r in rep_rows
        if r["exercise_name"] == "squat" and r["ml_status"] == "scored" and r["ml_prob_good"] is not None
    ]
    sq_low_conf = sum(
        1 for r in rep_rows if r["exercise_name"] == "squat" and r["ml_confidence_flag"] == "low_confidence"
    )
    sq_abstained = sum(
        1 for r in rep_rows if r["exercise_name"] == "squat" and r["ml_status"] == "insufficient_landmarks"
    )
    surya_steps = sum(1 for r in rep_rows if r["exercise_name"] == "surya_namaskar")
    surya_rounds = sum(int(s["total_reps"]) for s in sessions if s["exercise_name"] == "surya_namaskar")

    # Nutrition aggregates
    nut_rows = conn.execute(
        """
        SELECT meal_date,
               COALESCE(SUM(calories), 0) AS calories,
               COALESCE(SUM(protein_g), 0) AS protein_g,
               COALESCE(SUM(carbs_g), 0) AS carbs_g,
               COALESCE(SUM(fat_g), 0) AS fat_g
        FROM nutrition_logs
        WHERE user_id = ? AND meal_date >= ?
        GROUP BY meal_date
        """,
        (user["id"], start_dt.isoformat()),
    ).fetchall()
    logged_days = len(nut_rows)
    if logged_days > 0:
        nutrition_summary: Dict[str, Any] = {
            "logged_days": logged_days,
            "avg_calories": round(sum(float(r["calories"]) for r in nut_rows) / logged_days, 1),
            "avg_protein_g": round(sum(float(r["protein_g"]) for r in nut_rows) / logged_days, 1),
            "avg_carbs_g": round(sum(float(r["carbs_g"]) for r in nut_rows) / logged_days, 1),
            "avg_fat_g": round(sum(float(r["fat_g"]) for r in nut_rows) / logged_days, 1),
        }
    else:
        nutrition_summary = {
            "logged_days": 0,
            "avg_calories": None,
            "avg_protein_g": None,
            "avg_carbs_g": None,
            "avg_fat_g": None,
        }

    prog_done = int(
        conn.execute(
            "SELECT COUNT(*) AS cnt FROM program_completions WHERE user_id = ?",
            (user["id"],),
        ).fetchone()["cnt"]
    )

    completion_pct = min(
        100,
        round((total_sessions / max(expected_sessions, 1)) * 100),
    )

    # Honest missing-data & estimate notes
    data_notes: List[str] = []
    if total_sessions == 0:
        data_notes.append(f"No workout sessions were logged during this {period} window.")
    if not sq_probs:
        data_notes.append("No scored squat ML repetitions available in this period.")
    if logged_days == 0:
        data_notes.append("No nutrition entries recorded in this period (averages shown as N/A).")
    data_notes.append("Averages are computed strictly across days with logged entries.")

    return {
        "period": period,
        "days": days,
        "start_date": start_dt.isoformat(),
        "end_date": end_dt.isoformat(),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "user": {
            "full_name": user.get("full_name") or user.get("email"),
            "email": user.get("email"),
            "goal": goal,
        },
        "activity": {
            "total_sessions": total_sessions,
            "expected_sessions": expected_sessions,
            "goal_completion_pct": completion_pct,
            "total_reps_or_rounds": total_reps,
            "total_duration_seconds": total_duration,
            "avg_reps_per_session": avg_reps,
            "program_weeks_completed": prog_done,
        },
        "exercise_breakdown": exercise_breakdown,
        "trends": {
            "squat_avg_ml_prob_good": round(sum(sq_probs) / len(sq_probs), 4) if sq_probs else None,
            "squat_scored_reps": len(sq_probs),
            "squat_low_confidence_reps": sq_low_conf,
            "squat_abstained_reps": sq_abstained,
            "surya_completed_rounds": surya_rounds,
            "surya_verified_steps": surya_steps,
        },
        "nutrition": nutrition_summary,
        "data_quality_notes": data_notes,
        "disclaimers": {
            "squat_ml": RESEARCH_DISCLAIMER,
            "rule_verifiers": SURYA_RULE_DISCLAIMER,
            "nutrition": NUTRITION_DISCLAIMER,
        },
    }


def _render_pdf(summary: Dict[str, Any]) -> bytes:
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=f"AYUSETU {summary['period'].title()} Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AyusetuTitle",
        parent=styles["Heading1"],
        fontSize=19,
        textColor=colors.HexColor("#0f766e"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "AyusetuSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    sec_style = ParagraphStyle(
        "AyusetuSec",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "AyusetuBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#334155"),
    )
    disc_style = ParagraphStyle(
        "AyusetuDisc",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#64748b"),
    )

    story: List[Any] = []
    story.append(
        Paragraph(
            f"AYUSETU — {summary['period'].title()} Movement &amp; Wellness Report",
            title_style,
        )
    )
    story.append(
        Paragraph(
            f"Member: <b>{summary['user']['full_name']}</b> ({summary['user']['email']}) &nbsp;|&nbsp; "
            f"Goal: {summary['user']['goal']}<br/>"
            f"Window: {summary['start_date']} to {summary['end_date']} ({summary['days']} days) &nbsp;|&nbsp; "
            f"Generated: {summary['generated_at_utc']}",
            sub_style,
        )
    )

    # KPI Summary Table
    act = summary["activity"]
    tr = summary["trends"]
    nut = summary["nutrition"]
    ml_str = (
        f"{round(tr['squat_avg_ml_prob_good'] * 100, 1)}% ({tr['squat_scored_reps']} reps)"
        if tr["squat_avg_ml_prob_good"] is not None
        else "N/A (no scored reps)"
    )

    story.append(Paragraph("1. Activity &amp; Goal Summary", sec_style))
    kpi_data = [
        ["Metric", "Value", "Metric", "Value"],
        ["Total Sessions", f"{act['total_sessions']} / {act['expected_sessions']} target", "Goal Completion", f"{act['goal_completion_pct']}%"],
        ["Total Reps / Rounds", str(act["total_reps_or_rounds"]), "Total Duration", f"{act['total_duration_seconds']:.1f} s"],
        ["Squat ML Avg (p_good)", ml_str, "Program Weeks Done", str(act["program_weeks_completed"])],
        ["Surya Rounds / Steps", f"{tr['surya_completed_rounds']} / {tr['surya_verified_steps']}", "Squat Low-Conf / Abstain", f"{tr['squat_low_confidence_reps']} / {tr['squat_abstained_reps']}"],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[1.65 * inch, 1.85 * inch, 1.65 * inch, 1.85 * inch])
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8fafc")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(kpi_tbl)

    # Exercise breakdown table
    story.append(Paragraph("2. Exercise-Wise Breakdown", sec_style))
    ex_rows = [["Exercise", "Sessions", "Reps / Rounds", "Valid / Steps", "Avg ML p_good"]]
    if summary["exercise_breakdown"]:
        for ex in summary["exercise_breakdown"]:
            ex_rows.append(
                [
                    ex["exercise_name"].replace("_", " ").title(),
                    str(ex["sessions"]),
                    str(ex["total_reps"]),
                    str(ex["valid_reps"]),
                    f"{round(ex['avg_ml_prob_good'] * 100, 1)}%"
                    if ex["avg_ml_prob_good"] is not None
                    else "N/A",
                ]
            )
    else:
        ex_rows.append(["No workouts logged in period", "-", "-", "-", "-"])
    ex_tbl = Table(ex_rows, colWidths=[2.1 * inch, 1.0 * inch, 1.25 * inch, 1.25 * inch, 1.4 * inch])
    ex_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(ex_tbl)

    # Nutrition Summary
    story.append(Paragraph("3. Nutrition Summary (General Wellness Estimates)", sec_style))
    nut_tbl = Table(
        [
            ["Logged Days", "Avg Calories", "Avg Protein", "Avg Carbs", "Avg Fat"],
            [
                str(nut["logged_days"]),
                f"{nut['avg_calories']} kcal" if nut["avg_calories"] is not None else "N/A",
                f"{nut['avg_protein_g']} g" if nut["avg_protein_g"] is not None else "N/A",
                f"{nut['avg_carbs_g']} g" if nut["avg_carbs_g"] is not None else "N/A",
                f"{nut['avg_fat_g']} g" if nut["avg_fat_g"] is not None else "N/A",
            ],
        ],
        colWidths=[1.2 * inch, 1.45 * inch, 1.45 * inch, 1.45 * inch, 1.45 * inch],
    )
    nut_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#047857")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f8fafc")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(nut_tbl)

    # Data quality notes
    story.append(Paragraph("4. Data Completeness &amp; Notes", sec_style))
    for note in summary["data_quality_notes"]:
        story.append(Paragraph(f"- {note}", body_style))

    story.append(Spacer(1, 14))
    story.append(Paragraph("Scientific &amp; Wellness Disclaimers", sec_style))
    story.append(Paragraph(f"<b>Squat ML Models:</b> {summary['disclaimers']['squat_ml']}", disc_style))
    story.append(Spacer(1, 3))
    story.append(Paragraph(f"<b>Geometric Verifiers:</b> {summary['disclaimers']['rule_verifiers']}", disc_style))
    story.append(Spacer(1, 3))
    story.append(Paragraph(f"<b>Nutrition:</b> {summary['disclaimers']['nutrition']}", disc_style))

    doc.build(story)
    return buf.getvalue()


@router.get("/summary")
def get_report_summary(
    request: Request,
    period: str = Query(default="weekly", pattern="^(weekly|monthly)$"),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with open_db(get_db_path(request)) as conn:
        return _build_report_summary(conn, user, period)


@router.get("/export/pdf")
def export_report_pdf(
    request: Request,
    period: str = Query(default="weekly", pattern="^(weekly|monthly)$"),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Response:
    with open_db(get_db_path(request)) as conn:
        summary = _build_report_summary(conn, user, period)
    pdf_bytes = _render_pdf(summary)
    filename = f"ayusetu_{period}_report_{summary['end_date']}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
