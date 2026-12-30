# Surya Namaskar Dataset Readiness Note (Future ML Upgrade Path)

Phase 8 ships a **geometric joint-angle & body-orientation pose verifier + ordered sequence FSM** (`backend/analyzers/surya_namaskar.py`). It is **not** a trained ML classifier and makes zero claims of clinical or benchmark ML accuracy.

To upgrade from geometric verification to a **supervised ML pose/sequence classifier** in a future phase:

## 1. Licensing & Provenance Checklist
- Verify explicit **CC BY 4.0 / CC0 / permissive academic & derivative license** before acquiring any public video dataset (avoid scraped YouTube playlists without explicit reuse licenses).
- Preserve source DOI/URL, version, checksums (SHA-256), and raw video files separately from derived landmark arrays.
- Confirm consent & privacy compliance before collecting original participant recordings.

## 2. Recommended Capture Protocol
- **Camera View:** Primarily **sagittal (side profile)** at ~2–3 m distance, fixed tripod, 30 FPS (portrait or landscape keeping full head-to-foot clearance including overhead arms in `Hastauttanasana` and extended legs in `Dandasana`).
- **Minimum Diversity Target:** `≥ 30` distinct participants spanning height, flexibility, attire, lighting, and left/right facing directions.
- **Labeling Schema:**
  - `subject_id` (strictly unique per human participant for LOSO/GroupKFold splits)
  - `video_filename`, `view` (`side_left`, `side_right`, `diagonal`), `fps`
  - `round_index` (`1..R`)
  - `pose_step` (`1..12`), `pose_key` (`pranamasana`, ..., `adho_mukha_svanasana`)
  - `start_frame`, `hold_start_frame`, `hold_end_frame`, `end_frame`
  - `pose_quality_label` (`verified_good`, `needs_alignment`, `transition`, `occluded`) + optional specific fault tags (e.g., `sagging_hips_plank`, `bent_knees_downdog`, `shallow_lunge`)
  - Annotator ID & inter-rater agreement (e.g., Cohen's κ on ≥ 10% double-annotated clips)

## 3. Feature & Validation Upgrade Plan
- Reuse `extract_surya_features()` (`backend/analyzers/surya_namaskar.py`) + temporal sequence windows (e.g., 15–30 frames resampled).
- **Strict Evaluation:** Participant-level **Leave-One-Subject-Out (LOSO)** or grouped K-fold CV — never split frames or poses from the same participant across train/test.
- Plug the trained model cleanly into `SuryaNamaskarAnalyzer(ExerciseAnalyzer)` behind the existing `/api/analyze/surya/*` endpoints without changing the React UI.
