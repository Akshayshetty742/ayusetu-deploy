"""Central configuration for the AYUSETU backend."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

DEFAULT_DB_PATH = os.environ.get("AYUSETU_APP_DB_PATH", str(BASE_DIR / "ayusetu_app.db"))

# Verified artifact paths
MANIFEST_PATH = ARTIFACTS_DIR / "manifest.json"
TRAINING_CONFIG_PATH = ARTIFACTS_DIR / "training_config.json"
PRIMARY_MODEL_KEY = "soft_voting_svm_rf"
FALLBACK_MODEL_KEY = "random_forest_tuned"

MODEL_ARTIFACTS = {
    PRIMARY_MODEL_KEY: ARTIFACTS_DIR / "soft_voting_svm_rf_weak_label_research_v2.joblib",
    FALLBACK_MODEL_KEY: ARTIFACTS_DIR / "random_forest_tuned_weak_label_research_v2.joblib",
}
POSE_LANDMARKER_PATH = ARTIFACTS_DIR / "pose_landmarker_lite.task"

# Model training / gating parameters
MODEL_VERSION = "mendeley_phase_6_5_weak_label_research_v2"
TRAINING_FPS = 15.0
FPS_MISMATCH_TOLERANCE = 2.0  # Warn if |actual_fps - 15.0| > 2.0 FPS

MIN_VALID_DETECTION_PCT = 70.0
MIN_MEAN_LOWER_BODY_VISIBILITY = 0.50
MAX_MASKED_FRAME_PCT = 30.0
LOW_CONFIDENCE_LOW = 0.40
LOW_CONFIDENCE_HIGH = 0.60

RESEARCH_DISCLAIMER = (
    "Research baseline trained on weak video-level labels (good/bad) from "
    "frontal smartphone videos (15 FPS). NOT a clinical diagnosis or medical device."
)

# Auth & security defaults
SESSION_TTL_HOURS = int(os.environ.get("AYUSETU_SESSION_TTL_HOURS", "168"))  # 7 days
SESSION_COOKIE_NAME = "ayusetu_session"
BCRYPT_ROUNDS = int(os.environ.get("AYUSETU_BCRYPT_ROUNDS", "12"))
DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def _parse_allowed_origins(raw: str | None) -> list[str]:
    if not raw:
        return list(DEFAULT_ALLOWED_ORIGINS)
    origins = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    return origins or list(DEFAULT_ALLOWED_ORIGINS)


ALLOWED_ORIGINS = _parse_allowed_origins(os.environ.get("ALLOWED_ORIGINS"))
