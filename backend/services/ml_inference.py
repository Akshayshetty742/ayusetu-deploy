"""Phase 6.5 squat quality ML inference service.

Loads verified artifacts strictly from `ayusetu-app/artifacts/`:
- Primary: `soft_voting_svm_rf` (Soft-Voting Ensemble: tuned calibrated SVM + tuned RF)
- Optional fallback/comparison: `random_forest_tuned`

Always includes:
- SHA-256 verification against `artifacts/manifest.json` on load.
- Exact 33-feature schema & finiteness validation.
- `low_confidence` flag when `0.40 <= p_good <= 0.60`.
- Explicit FPS-mismatch warning metadata when `|actual_fps - 15.0| > 2.0`.
- Explicit research baseline disclaimer (NOT a clinical diagnosis).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional

import joblib
import numpy as np

from backend.analyzers.rep_features import FEATURE_NAMES_V2, RepFeatureExtractionResult
from backend.config import (
    FALLBACK_MODEL_KEY,
    FPS_MISMATCH_TOLERANCE,
    LOW_CONFIDENCE_HIGH,
    LOW_CONFIDENCE_LOW,
    MANIFEST_PATH,
    MODEL_ARTIFACTS,
    MODEL_VERSION,
    PRIMARY_MODEL_KEY,
    RESEARCH_DISCLAIMER,
    TRAINING_CONFIG_PATH,
    TRAINING_FPS,
)

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


@dataclass
class MLPredictionResult:
    """Structured inference result returned per completed repetition."""

    status: str  # "scored" | "insufficient_landmarks" | "unavailable"
    model_key: str
    model_version: str
    prob_good: Optional[float] = None
    label: Optional[str] = None  # "good" | "bad" | None
    confidence_flag: Optional[str] = None  # "normal" | "low_confidence" | None
    reason: Optional[str] = None
    training_fps: float = TRAINING_FPS
    actual_fps: Optional[float] = None
    fps_mismatch_warning: bool = False
    fps_mismatch_message: Optional[str] = None
    latency_ms: float = 0.0
    disclaimer: str = RESEARCH_DISCLAIMER
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "model_key": self.model_key,
            "model_version": self.model_version,
            "prob_good": round(self.prob_good, 6) if self.prob_good is not None else None,
            "label": self.label,
            "confidence_flag": self.confidence_flag,
            "reason": self.reason,
            "training_fps": self.training_fps,
            "actual_fps": self.actual_fps,
            "fps_mismatch_warning": self.fps_mismatch_warning,
            "fps_mismatch_message": self.fps_mismatch_message,
            "latency_ms": round(self.latency_ms, 3),
            "disclaimer": self.disclaimer,
            "diagnostics": self.diagnostics,
        }


class SquatQualityInferenceService:
    """Loads verified Phase 6.5 pipelines and scores validated 33-feature vectors."""

    def __init__(
        self,
        *,
        default_model_key: str = PRIMARY_MODEL_KEY,
        verify_checksums: bool = True,
        manifest_path: Path = MANIFEST_PATH,
        training_config_path: Path = TRAINING_CONFIG_PATH,
        model_paths: Optional[Mapping[str, Path]] = None,
    ) -> None:
        self.default_model_key = default_model_key
        self.model_paths = dict(model_paths or MODEL_ARTIFACTS)
        self.manifest_path = Path(manifest_path)
        self.training_config_path = Path(training_config_path)
        self.verify_checksums = verify_checksums

        if self.default_model_key not in self.model_paths:
            raise ValueError(f"Unknown default_model_key: {self.default_model_key}")

        self.expected_features: List[str] = self._load_expected_features()
        if self.expected_features != FEATURE_NAMES_V2:
            raise RuntimeError(
                "Feature schema mismatch between training_config.json and FEATURE_NAMES_V2."
            )

        self._checksums = self._load_manifest_checksums() if verify_checksums else {}
        self._models: Dict[str, Any] = {}
        self._load_model(PRIMARY_MODEL_KEY)
        if FALLBACK_MODEL_KEY in self.model_paths:
            self._load_model(FALLBACK_MODEL_KEY)

    def _load_expected_features(self) -> List[str]:
        with open(self.training_config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        feats = cfg.get("feature_names")
        if not isinstance(feats, list) or len(feats) != 33:
            raise RuntimeError(f"Invalid feature_names in {self.training_config_path}")
        return [str(x) for x in feats]

    def _load_manifest_checksums(self) -> Dict[str, str]:
        with open(self.manifest_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        return {
            str(entry["filename"]): str(entry["sha256"]).lower()
            for entry in data.get("artifacts", [])
        }

    def _load_model(self, model_key: str) -> Any:
        path = Path(self.model_paths[model_key])
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        if self.verify_checksums:
            expected_hash = self._checksums.get(path.name)
            if not expected_hash:
                raise RuntimeError(f"Artifact {path.name} missing from {self.manifest_path}")
            actual_hash = _sha256_file(path)
            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"SHA-256 verification failed for {path.name}: "
                    f"expected {expected_hash}, got {actual_hash}"
                )
        model = joblib.load(path)
        self._models[model_key] = model
        return model

    @property
    def available_models(self) -> List[str]:
        return sorted(self._models.keys())

    def _check_fps_mismatch(self, actual_fps: Optional[float]) -> tuple[bool, Optional[str]]:
        if actual_fps is None or actual_fps <= 0:
            return False, None
        if abs(actual_fps - TRAINING_FPS) > FPS_MISMATCH_TOLERANCE:
            msg = (
                f"Capture FPS ({actual_fps:.2f}) differs from model training FPS "
                f"({TRAINING_FPS:.1f}); temporal/jerk features may experience domain shift."
            )
            logger.warning(msg)
            return True, msg
        return False, None

    def predict_from_vector(
        self,
        feature_vector: np.ndarray,
        *,
        feature_names: Optional[List[str]] = None,
        model_key: Optional[str] = None,
        actual_fps: Optional[float] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> MLPredictionResult:
        """Score a validated 33-element numpy feature vector."""
        chosen_key = model_key or self.default_model_key
        if chosen_key not in self._models:
            raise ValueError(
                f"Model {chosen_key!r} not loaded. Available: {self.available_models}"
            )

        if feature_names is not None and list(feature_names) != self.expected_features:
            raise ValueError("Feature names/order do not match exact 33-feature training schema.")

        arr = np.asarray(feature_vector, dtype=np.float64)
        if arr.shape != (33,):
            raise ValueError(f"Expected feature vector shape (33,), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature vector contains NaN or Inf values.")

        fps_warn, fps_msg = self._check_fps_mismatch(actual_fps)

        t0 = time.perf_counter()
        probs = self._models[chosen_key].predict_proba(arr.reshape(1, -1))[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        prob_good = float(probs[1])
        label = "good" if prob_good >= 0.5 else "bad"
        conf_flag = (
            "low_confidence"
            if LOW_CONFIDENCE_LOW <= prob_good <= LOW_CONFIDENCE_HIGH
            else "normal"
        )

        return MLPredictionResult(
            status="scored",
            model_key=chosen_key,
            model_version=MODEL_VERSION,
            prob_good=prob_good,
            label=label,
            confidence_flag=conf_flag,
            training_fps=TRAINING_FPS,
            actual_fps=actual_fps,
            fps_mismatch_warning=fps_warn,
            fps_mismatch_message=fps_msg,
            latency_ms=latency_ms,
            diagnostics=dict(diagnostics or {}),
        )

    def predict_from_dict(
        self,
        features: Mapping[str, float],
        *,
        model_key: Optional[str] = None,
        actual_fps: Optional[float] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> MLPredictionResult:
        """Score a feature dictionary after verifying exact key coverage and order."""
        missing = [k for k in self.expected_features if k not in features]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        vec = np.array([float(features[k]) for k in self.expected_features], dtype=np.float64)
        return self.predict_from_vector(
            vec,
            feature_names=self.expected_features,
            model_key=model_key,
            actual_fps=actual_fps,
            diagnostics=diagnostics,
        )

    def predict_from_extraction(
        self,
        extraction: RepFeatureExtractionResult,
        *,
        model_key: Optional[str] = None,
        actual_fps: Optional[float] = None,
    ) -> MLPredictionResult:
        """Handle abstention cleanly when extraction status != 'ok', else run inference."""
        chosen_key = model_key or self.default_model_key
        fps_warn, fps_msg = self._check_fps_mismatch(actual_fps)

        if extraction.status != "ok" or extraction.feature_vector is None:
            return MLPredictionResult(
                status="insufficient_landmarks",
                model_key=chosen_key,
                model_version=MODEL_VERSION,
                reason=extraction.reason or "Insufficient landmark quality.",
                training_fps=TRAINING_FPS,
                actual_fps=actual_fps,
                fps_mismatch_warning=fps_warn,
                fps_mismatch_message=fps_msg,
                diagnostics=dict(extraction.diagnostics),
            )

        return self.predict_from_vector(
            extraction.feature_vector,
            feature_names=self.expected_features,
            model_key=chosen_key,
            actual_fps=actual_fps,
            diagnostics=extraction.diagnostics,
        )
