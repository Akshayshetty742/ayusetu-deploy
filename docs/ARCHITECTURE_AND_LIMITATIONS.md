# Architecture, Security & Limitations

This document summarizes the technical design, security posture, and scientific limitations of **AYUSETU (`PW26_SMJ_01`)** as implemented in `ayusetu-app/`.

---

## 1. Modular `ExerciseAnalyzer` Plugin Architecture

All exercise pipelines implement the `ExerciseAnalyzer` abstract base class (`backend/analyzers/base.py`) and self-register via `@register_analyzer`:

```text
React + TypeScript + Vite (:5173, /api proxy w/ ws:true)
   │  HTTP-only SameSite=Lax Cookie Auth (REST + WebSocket)
   ▼
FastAPI (backend/main.py)
   ├── routers/auth.py       → /api/auth/*
   ├── routers/analysis.py   → /api/analyze/*          (SquatAnalyzer — dual FSM + ML)
   ├── routers/surya.py      → /api/analyze/surya/*    (SuryaNamaskarAnalyzer — 12-pose)
   ├── routers/exercises.py  → /api/analyze/exercise/* (LungeAnalyzer, PushupAnalyzer)
   └── routers/platform.py   → /api/dashboard, /profile, /sessions, /programs, /nutrition, /recommendations
```

| Analyzer Key | Class | `uses_sequence_pipeline` | Method | ML Model Used |
| :--- | :--- | :---: | :--- | :--- |
| `squat` | `SquatAnalyzer` | `False` | Real-time FSM + clean v2 33-feature ML scoring | `soft_voting_svm_rf` (primary) / `random_forest_tuned` (fallback) |
| `surya_namaskar` | `SuryaNamaskarAnalyzer` | `True` | Geometric 3D joint-angle & body-orientation verifier + ordered 12-pose FSM | **None** (`geometric_rule_verifier`) |
| `lunges` | `LungeAnalyzer` | `False` | Geometric 3D front/back knee angle + torso lean check + hysteresis FSM | **None** (`geometric_rule_verifier`) |
| `pushups` | `PushupAnalyzer` | `False` | Geometric 3D elbow angle + hip sag/pike body-line check + hysteresis FSM | **None** (`geometric_rule_verifier`) |

New exercises can be added by subclassing `ExerciseAnalyzer`, registering with `@register_analyzer`, and mounting a route or extending `SUPPORTED_RULE_EXERCISES` — without modifying existing squat ML artifacts or frontend auth/platform flows.

---

## 2. Data, Auth & Upload Security Design

- **Password Hashing:** `bcrypt` with unique per-user salts (`backend/auth.py`). Plaintext passwords are never stored or logged.
- **Session Tokens:** Cryptographically random tokens issued as **HTTP-only, `SameSite=Lax`** cookies (`SESSION_COOKIE_NAME`; `Secure` controlled by `AYUSETU_COOKIE_SECURE=true` in HTTPS deployments). Only **SHA-256 token hashes** are stored in SQLite `auth_sessions`; expired sessions are purged on startup.
- **WebSocket Authorization:** Both `/api/analyze/live`, `/api/analyze/surya/live`, and `/api/analyze/exercise/{exercise_name}/live` validate the HTTP-only session cookie before accepting frames and reject unauthenticated clients with close code `4401` (unsupported exercises with `4404`).
- **Database Safety:** SQLite schema with 9 tables (`users`, `auth_sessions`, `user_profiles`, `workout_sessions`, `workout_reps`, `nutrition_logs`, `rehab_programs`, `program_completions`, `recommendations_log`), `PRAGMA foreign_keys = ON` (cascade deletes), user-scoped ownership checks (`WHERE user_id = ?`), and strictly parameterized SQL queries.
- **Upload Privacy & Cleanup:** Video uploads are restricted by extension (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`), capped at `100 MB`, written to an isolated temp file strictly during OpenCV/MediaPipe processing, and **always deleted in a `finally` block**.
- **Model Artifact Integrity:** All files in `artifacts/` (`soft_voting_svm_rf_weak_label_research_v2.joblib`, `random_forest_tuned_weak_label_research_v2.joblib`, `training_config.json`, `pose_landmarker_lite.task`) are SHA-256 verified against `artifacts/manifest.json` during FastAPI lifespan startup.
- **CORS:** Restricted to configured localhost development origins (`ALLOWED_ORIGINS`) with credentials enabled.

---

## 3. Scientific Distinctions & Known Limitations

1. **Squat ML Weak Labels (`weak_label_research_v2`):**
   - Training labels came from **video-level** `good` / `bad` annotations in the Mendeley Multi-View Fitness Exercises Dataset (frontal view, 15 FPS, 25 participants, 642 segmented repetitions). Individual repetitions inside a "bad" video may still have decent mechanics (and vice versa), creating label noise.
   - Because of this weak supervision, high-confidence probability outputs are not clinically calibrated; the app flags `0.40 ≤ p_good ≤ 0.60` as `low_confidence` and abstains (`insufficient_landmarks`) on poor framing/visibility.
2. **FPS Domain Shift:**
   - Training features were extracted from ~15 FPS source videos. Typical webcams and uploads run at ~30 FPS. The backend explicitly logs and surfaces `fps_mismatch_warning = True` when `|capture_fps - 15.0| > 2.0`.
3. **Rule-Based Geometric Analyzers (Surya Namaskar, Lunges, Push-ups):**
   - Rely on hand-tuned 3D MediaPipe landmark angle thresholds, hold durations, and hysteresis margins. While deterministic and interpretable, threshold sensitivity can vary with camera angle (side profile recommended), clothing, lighting, and individual mobility.
   - They are **not** trained ML classifiers and carry no benchmark ML accuracy claim.
4. **Monocular Depth & Occlusion:**
   - MediaPipe estimates pseudo-depth (`z`) from a single 2D RGB camera; extreme oblique angles or self-occlusion degrade angle estimates.
5. **No Clinical or Medical Nutrition Claims:**
   - Neither exercise scoring nor nutrition tracking constitutes medical advice, rehabilitation clearance, or clinical diagnosis.

---

## 4. Phase-II Future Work

- **Temporal Landmark Extraction (`RunningMode.VIDEO`):** Upgrade MediaPipe processing for video uploads from per-frame detection to stateful `RunningMode.VIDEO` tracking to reduce jitter and improve occlusion recovery.
- **Manual Rep-Level Squat Labeling:** Collect clinician/trainer-verified **per-repetition** quality labels (and specific fault tags such as knee valgus, shallow depth, forward lean) across multiple camera angles and frame rates, evaluated strictly via participant-level LOSO.
- **Licensed Surya Namaskar Dataset & ML Classifier:** Follow [SURYA_NAMASKAR_DATASET_READINESS.md](SURYA_NAMASKAR_DATASET_READINESS.md) to acquire or collect a permissively licensed (`CC BY 4.0` / `CC0`), participant-grouped sagittal dataset (`≥ 30` subjects) and plug a supervised pose/sequence classifier into `SuryaNamaskarAnalyzer` behind the existing `/api/analyze/surya/*` API.
- **Frontend Code Splitting & Deployment Hardening:** Split the Vite production bundle via dynamic imports/manual chunks to reduce initial load size, enable HTTPS + `AYUSETU_COOKIE_SECURE=true`, and migrate SQLite to PostgreSQL for multi-user production hosting.
