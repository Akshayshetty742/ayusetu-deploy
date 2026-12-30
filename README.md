# AYUSETU – An AI-Powered Personalized Fitness and Rehabilitation Platform

**Final-Year B.Tech Capstone Project (`PW26_SMJ_01`)**  
**Department of Computer Science and Engineering (AI & ML), PES University, Bengaluru**  
**Project Guide:** Dr. Sudhamani M. J.  
**Team Members:** Akshaya B., Abhishek P. H., Amar Patil, Amith Prasad S. G.

> [!IMPORTANT]
> **Scientific & Clinical Disclaimers:**
> - **Bodyweight Squats (Phase 6.5 ML):** Quality scores are produced by **exploratory research baselines (`weak_label_research_v2`)** trained on **weak video-level labels** (`good` / `bad`) from **frontal-view** smartphone videos (15 FPS). **They are NOT a clinical diagnosis or medical device.**
> - **Surya Namaskar (Phase 8), Lunges & Push-ups (Phase 9):** Powered strictly by **rule-based geometric 3D joint-angle & FSM verifiers**. They do **not** reuse squat ML models, are **not ML-trained**, and are **not clinically validated**.
> - **Nutrition Logging:** Provided for **general wellness tracking only** — NOT medical nutrition therapy or individualized dietary advice. Consult a qualified clinician or dietitian.

---

## Application Overview

AYUSETU is a full-stack, dark-mode web platform combining **MediaPipe PoseLandmarker** 3D pose estimation, modular biomechanical exercise analyzers (`ExerciseAnalyzer` plugin registry), SHA-256 verified ML research models for bodyweight squats, rule-based sequence/rep verifiers for Surya Namaskar, Lunges, and Push-ups, and authenticated workout/wellness tracking.

| Module | Engine / Approach | Frontend Page | Key Backend Routes |
| :--- | :--- | :--- | :--- |
| **Authentication** | `bcrypt` + HTTP-only `SameSite=Lax` cookie, SHA-256 hashed DB session tokens | Login / Register | `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me` |
| **Bodyweight Squats** | Dual real-time FSM + Phase 6.5 ML (`soft_voting_svm_rf` primary, `random_forest_tuned` fallback, 33 clean v2 features) | Squat Analysis | `GET /api/analyze/models`, `POST /api/analyze/upload`, `WS /api/analyze/live` |
| **Surya Namaskar (Phase 8)** | 12-pose geometric 3D joint-angle & body-orientation verifier + ordered sequence FSM (hold smoothing, hysteresis, grace frames, out-of-order rejection) | Surya Namaskar | `GET /api/analyze/surya/poses`, `POST /api/analyze/surya/upload`, `WS /api/analyze/surya/live` |
| **Lunges & Push-ups (Phase 9)** | Rule-based geometric 3D joint-angle & hysteresis FSM analyzers (front/back knee & torso lean; elbow & hip sag/pike body-line) | Exercises | `GET /api/analyze/exercise/list`, `POST /api/analyze/exercise/{exercise_name}/upload`, `WS /api/analyze/exercise/{exercise_name}/live` |
| **Dashboard & Analytics** | KPI summary, Recharts session trends, weekly goal progress | Dashboard | `GET /api/dashboard` |
| **Workout History** | Filterable session list, per-rep drill-down, delete confirmation | Workout History | `GET /api/sessions`, `GET /api/sessions/{session_id}`, `DELETE /api/sessions/{session_id}` |
| **Rehab & Mobility Programs** | Seeded starter plans, week completion tracking, Phase 8 Surya Namaskar card | Rehab Programs | `GET /api/programs`, `POST /api/programs/{program_id}/complete` |
| **Nutrition Logging** | Daily meal & macro tracker (calories, protein, carbs, fat) + general-wellness disclaimer | Nutrition | `GET /api/nutrition`, `POST /api/nutrition`, `DELETE /api/nutrition/{log_id}` |
| **Explainable Recommendations** | Deterministic rule-based insights with explicit trigger rationales & acknowledge toggle | Recommendations | `GET /api/recommendations`, `POST /api/recommendations/{rec_id}/acknowledge` |
| **Profile & Settings** | Goals, experience level, weekly workout/macro targets, units, voice coaching toggle | Profile & Settings | `GET /api/profile`, `PUT /api/profile` |
| **Health Check** | Server status, verified model keys, version, disclaimer | — | `GET /api/health` |

*(For internal architecture, security design, and Phase-II roadmap, see [docs/ARCHITECTURE_AND_LIMITATIONS.md](docs/ARCHITECTURE_AND_LIMITATIONS.md) and [docs/SURYA_NAMASKAR_DATASET_READINESS.md](docs/SURYA_NAMASKAR_DATASET_READINESS.md).)*

---

## Verified Phase 6.5 Squat ML Performance (Exploratory Baselines)

Evaluated via **strict nested 25-fold participant-level LOSO × 5-fold inner `GroupKFold`** on the Mendeley frontal squat subset (`N = 642` segmented repetitions, `25` subjects, `33` clean v2 features, weak video-level labels `good=314` / `bad=328`):

| Model | Role | Pooled Acc | Balanced Acc | F1-score | Pooled ROC-AUC | Fold-Mean ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`soft_voting_svm_rf`** | **Primary (Default)** | **69.78%** | **69.82%** | **69.88%** | **0.7453** | **0.8039 ± 0.1882** |
| `random_forest_tuned` | Optional Fallback | 68.07% | 68.13% | 68.51% | 0.7443 | 0.8024 ± 0.1872 |
| `svm_rbf_tuned` | Research Ref | 69.00% | 68.98% | 68.26% | 0.7278 | 0.7694 ± 0.1982 |
| `extra_trees_tuned` | Research Ref | 66.51% | 66.65% | 68.05% | 0.7400 | 0.8021 ± 0.1801 |

**Built-in Squat ML Inference Guardrails:**
- **Abstention (`insufficient_landmarks`):** Triggered if landmark detection `< 70%`, mean lower-body visibility `< 0.50`, or masked/inverted frames `> 30%`.
- **Uncertainty Flag (`low_confidence`):** Shown whenever `0.40 ≤ p_good ≤ 0.60`.
- **FPS Mismatch Warning:** Logged and surfaced whenever `|capture_fps - 15.0| > 2.0` FPS (e.g., `29.97 FPS` webcams/uploads).
- **Artifact Integrity:** Models and `pose_landmarker_lite.task` are SHA-256 verified against `artifacts/manifest.json` at FastAPI startup.

### Stage 4 End-to-End Video Validation (`tests/data/`)

| Video | Model | Frames | FPS (Warn) | Reps (`FSM Valid`) | ML Scored / Insuff / Low Conf | Avg `p_good` | Avg ML Latency | Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `demo_squats.mp4` | `soft_voting_svm_rf` | 529/529 | 29.97 (`True`) | 4 (3) | 4 / 0 / 4 | `0.4170` | 27.56 ms | 17.66 s |
| `demo_squats.mp4` | `random_forest_tuned` | 529/529 | 29.97 (`True`) | 4 (3) | 4 / 0 / 4 | `0.4738` | 12.95 ms | 17.58 s |
| `squat.mp4` | `soft_voting_svm_rf` | 614/614 | 29.97 (`True`) | 2 (2) | 2 / 0 / 2 | `0.4312` | 21.18 ms | 20.51 s |
| `squat.mp4` | `random_forest_tuned` | 614/614 | 29.97 (`True`) | 2 (2) | 2 / 0 / 2 | `0.5067` | 14.27 ms | 18.96 s |

*(0 leaked temp upload files verified before & after all runs.)*

---

## Local Startup (Windows PowerShell)

### 1. Start the FastAPI Backend (`:8000`)

```powershell
cd C:\Users\shett\OneDrive\Desktop\ayusetu-app
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Verify health endpoint: `http://127.0.0.1:8000/api/health`

### 2. Start the React / Vite Frontend (`:5173`)

In a second PowerShell window:

```powershell
cd C:\Users\shett\OneDrive\Desktop\ayusetu-app\frontend
npm install   # first time only
npm run dev
```

Open **`http://localhost:5173`**. Vite proxies both REST and WebSocket `/api/*` requests to `http://127.0.0.1:8000` on the same origin so HTTP-only `SameSite=Lax` cookies work seamlessly.

### Live Demo Checklist
1. Register a new account (or sign in) and confirm `/api/auth/me` loads profile preferences.
2. Open **Squat Analysis → Video Upload**, upload `tests/data/demo_squats.mp4`, confirm dual FSM + ML rep cards, `low_confidence` badge, `fps_mismatch_warning` banner, and persistent research disclaimer.
3. Open **Squat Analysis → Live Webcam** (good lighting, frontal head-to-ankle view) to show real-time skeleton overlay, phase/rep counter, and optional Web Speech voice coaching.
4. Open **Surya Namaskar** to showcase the 12-pose ordered sequence tracker, hold progress bar, out-of-order warning, and rule-based verifier disclaimer.
5. Open **Exercises** to switch between **Lunges** and **Push-ups** (live webcam or video upload) and highlight torso-lean / hip-sag / hip-pike alignment cues.
6. Walk through **Dashboard**, **Workout History** (drill-down & delete), **Rehab Programs**, **Nutrition** (wellness disclaimer), **Recommendations** (trigger rationales), and **Profile & Settings**.

---

## Running Tests & Production Build

```powershell
# Full backend, ML, Surya Namaskar, Lunges & Push-ups test suite
cd C:\Users\shett\OneDrive\Desktop\ayusetu-app
pytest -v -W "ignore:Setting the shape on a NumPy array:DeprecationWarning"

# Frontend type-check & production build
cd C:\Users\shett\OneDrive\Desktop\ayusetu-app\frontend
npx tsc --noEmit
npm run build
```

### Final Verification Status
- **Backend & Analyzer Tests (`pytest`):** **`30 passed`** (0 failed) — covers DB schema/FK cascade, `bcrypt` auth & hashed sessions, artifact SHA-256 checksums, exact 33-feature parity against `mendeley_squat_features_clean_v2.csv`, ML inference/abstention/FPS warnings, Squat API/WebSocket/upload cleanup, Surya Namaskar 12-pose sequence & API, and Lunges/Push-ups geometric analyzers & API.
- **Frontend Type-Check (`npx tsc --noEmit`):** **0 errors** (`TSC_EXIT=0`).
- **Frontend Production Build (`npm run build`):** **0 errors** (`BUILD_EXIT=0`, `2009 modules transformed`; informational Vite chunk-size notice only for the single bundled JS file).
