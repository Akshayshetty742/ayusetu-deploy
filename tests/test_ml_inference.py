"""Unit tests for Phase 6.5 ML inference service."""

import numpy as np
import pytest

from backend.analyzers.rep_features import FEATURE_NAMES_V2, RepFeatureExtractionResult
from backend.config import FALLBACK_MODEL_KEY, PRIMARY_MODEL_KEY
from backend.services.ml_inference import SquatQualityInferenceService


@pytest.fixture(scope="module")
def service() -> SquatQualityInferenceService:
    return SquatQualityInferenceService(verify_checksums=True)


def _sample_feature_dict() -> dict[str, float]:
    return {
        "rep_duration_seconds": 1.9,
        "descent_duration_seconds": 0.95,
        "ascent_duration_seconds": 0.95,
        "descent_ascent_ratio": 1.0,
        "movement_smoothness_jerk": 5.3,
        "left_knee_min_angle": 20.0,
        "left_knee_max_angle": 145.0,
        "left_knee_mean_angle": 80.0,
        "left_knee_rom": 125.0,
        "right_knee_min_angle": 21.0,
        "right_knee_max_angle": 146.0,
        "right_knee_mean_angle": 81.0,
        "right_knee_rom": 125.0,
        "mean_knee_inflection_angle": 20.5,
        "mean_knee_rom": 125.0,
        "left_hip_min_angle": 18.0,
        "left_hip_max_angle": 158.0,
        "left_hip_rom": 140.0,
        "right_hip_min_angle": 19.0,
        "right_hip_max_angle": 157.0,
        "right_hip_rom": 138.0,
        "coronal_torso_tilt_mean": 4.0,
        "coronal_torso_tilt_max": 12.0,
        "torso_femur_angle_inflection": 24.0,
        "relative_squat_depth": 0.58,
        "hip_knee_vertical_ratio_inflection": 0.45,
        "valgus_ratio_baseline": 0.90,
        "valgus_ratio_inflection": 1.25,
        "valgus_collapse_drop": -0.35,
        "knee_angle_asymmetry_mean": 6.0,
        "knee_angle_asymmetry_max": 18.0,
        "hip_angle_asymmetry_mean": 6.5,
        "normalized_lateral_pelvic_shift": 0.28,
    }


def test_loads_both_verified_models(service: SquatQualityInferenceService):
    assert PRIMARY_MODEL_KEY in service.available_models
    assert FALLBACK_MODEL_KEY in service.available_models
    assert len(service.expected_features) == 33


def test_primary_and_fallback_prediction_and_fps_warning(service: SquatQualityInferenceService):
    feats = _sample_feature_dict()

    # Primary at training FPS (15.0) -> no FPS warning
    r1 = service.predict_from_dict(feats, actual_fps=15.0)
    assert r1.status == "scored"
    assert r1.model_key == PRIMARY_MODEL_KEY
    assert 0.0 <= r1.prob_good <= 1.0
    assert r1.label in {"good", "bad"}
    assert r1.confidence_flag in {"normal", "low_confidence"}
    assert r1.fps_mismatch_warning is False
    assert r1.latency_ms >= 0.0
    assert "NOT a clinical diagnosis" in r1.disclaimer

    # Optional fallback at webcam FPS (29.97) -> FPS mismatch warning logged
    r2 = service.predict_from_dict(feats, model_key=FALLBACK_MODEL_KEY, actual_fps=29.97)
    assert r2.status == "scored"
    assert r2.model_key == FALLBACK_MODEL_KEY
    assert r2.fps_mismatch_warning is True
    assert "15.0" in (r2.fps_mismatch_message or "")


def test_validation_rejects_bad_vectors(service: SquatQualityInferenceService):
    # Wrong length
    with pytest.raises(ValueError):
        service.predict_from_vector(np.zeros(32))

    # Wrong feature order
    wrong_order = list(FEATURE_NAMES_V2)
    wrong_order[0], wrong_order[1] = wrong_order[1], wrong_order[0]
    with pytest.raises(ValueError):
        service.predict_from_vector(np.zeros(33), feature_names=wrong_order)

    # NaN / Inf
    bad = np.zeros(33)
    bad[5] = np.nan
    with pytest.raises(ValueError):
        service.predict_from_vector(bad)

    bad_inf = np.zeros(33)
    bad_inf[0] = np.inf
    with pytest.raises(ValueError):
        service.predict_from_vector(bad_inf)

    # Missing key in dict
    d = _sample_feature_dict()
    del d["valgus_ratio_inflection"]
    with pytest.raises(ValueError):
        service.predict_from_dict(d)


def test_abstention_passthrough_for_insufficient_landmarks(service: SquatQualityInferenceService):
    ext = RepFeatureExtractionResult(
        status="insufficient_landmarks",
        reason="Test occlusion",
        features=None,
        feature_vector=None,
        diagnostics={"valid_detection_pct": 50.0},
    )
    res = service.predict_from_extraction(ext, actual_fps=30.0)
    assert res.status == "insufficient_landmarks"
    assert res.prob_good is None
    assert res.label is None
    assert res.reason == "Test occlusion"
    assert res.fps_mismatch_warning is True
