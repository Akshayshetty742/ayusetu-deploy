"""Unit tests for exact Phase 6.4 clean v2 33-feature extraction & parity."""

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from backend.analyzers.base import ExerciseAnalyzer, FrameAnalysis, SessionSummary, get_analyzer_registry, register_analyzer
from backend.analyzers.geometry import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
)
from backend.analyzers.rep_features import (
    FEATURE_NAMES_V2,
    RepFeatureBuffer,
    StandingBaselines,
    compute_upright_baselines,
    extract_clean_v2_rep_features,
)
from backend.config import TRAINING_CONFIG_PATH

DEV_ROOT = Path(r"C:\Users\shett\OneDrive\Desktop\AYUSETU_DATASET_DEVELOPMENT")
V2_CSV = DEV_ROOT / "models" / "mendeley_phase_6_4" / "mendeley_squat_features_clean_v2.csv"
NPZ_DIR = DEV_ROOT / "data" / "processed" / "mendeley_landmarks"


def test_feature_schema_matches_training_config_exactly():
    with open(TRAINING_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    assert len(FEATURE_NAMES_V2) == 33
    assert FEATURE_NAMES_V2 == cfg["feature_names"]
    assert "rep_frame_count" not in FEATURE_NAMES_V2
    assert "mean_lower_body_visibility" not in FEATURE_NAMES_V2
    assert "min_lower_body_visibility" not in FEATURE_NAMES_V2


@pytest.mark.skipif(not V2_CSV.is_file(), reason="Reference Phase 6.4 CSV unavailable")
def test_exact_numeric_parity_against_phase_6_4_clean_v2_csv():
    """Verify ported extractor reproduces exact Phase 6.4 CSV values across real NPZ reps."""
    df_v2 = pd.read_csv(V2_CSV)
    # Sample 12 real repetitions across diverse subjects (including masked/inverted reps)
    sample_indices = np.linspace(0, len(df_v2) - 1, 12, dtype=int)
    checked = 0
    for idx in sample_indices:
        row = df_v2.iloc[int(idx)]
        stem = os.path.splitext(str(row["video_filename"]))[0]
        npz_path = NPZ_DIR / f"{stem}_landmarks.npz"
        with np.load(npz_path) as z:
            coords = z["coords"]
            det = z["detected"]
        baselines = compute_upright_baselines(coords, det)
        sf = int(row["start_frame"])
        infl_f = int(row["inflection_frame"])
        ef = int(row["end_frame"])
        fps = float(row["fps"])

        res = extract_clean_v2_rep_features(
            coords_window=coords[sf : ef + 1],
            detected_mask=det[sf : ef + 1],
            inflection_offset=infl_f - sf,
            fps=fps,
            baselines=baselines,
            enforce_gating=False,
            round_decimals=4,
        )
        assert res.status == "ok"
        assert res.features is not None
        for col in FEATURE_NAMES_V2:
            expected = float(row[col])
            actual = float(res.features[col])
            assert abs(actual - expected) <= 1e-3, (
                f"Parity mismatch on {row['rep_id']} feature {col}: "
                f"actual={actual}, expected={expected}"
            )
        checked += 1
    assert checked == 12


def _make_synthetic_squat_window(n_frames: int = 30, vis: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    coords = np.zeros((n_frames, 33, 5), dtype=np.float32)
    det = np.ones(n_frames, dtype=bool)
    coords[:, LEFT_SHOULDER, :3] = [0.42, 0.25, 0.0]
    coords[:, RIGHT_SHOULDER, :3] = [0.58, 0.25, 0.0]
    coords[:, LEFT_HIP, :3] = [0.44, 0.50, 0.0]
    coords[:, RIGHT_HIP, :3] = [0.56, 0.50, 0.0]
    coords[:, LEFT_ANKLE, :3] = [0.43, 0.88, 0.0]
    coords[:, RIGHT_ANKLE, :3] = [0.57, 0.88, 0.0]
    coords[:, :, 3] = vis
    coords[:, :, 4] = vis
    for f in range(n_frames):
        p = np.sin(np.pi * f / (n_frames - 1))
        coords[f, LEFT_HIP, 1] = 0.50 + 0.16 * p
        coords[f, RIGHT_HIP, 1] = 0.50 + 0.16 * p
        coords[f, LEFT_KNEE, :3] = [0.43, 0.70 + 0.05 * p, -0.18 * p]
        coords[f, RIGHT_KNEE, :3] = [0.57, 0.70 + 0.05 * p, -0.18 * p]
    return coords, det


def test_rep_feature_buffer_and_masking_of_inverted_torso_and_oof():
    coords, det = _make_synthetic_squat_window(30, vis=0.95)
    # Inject 2 corrupted frames (1 torso-inverted, 1 out-of-frame) — well under 30%
    coords[5, LEFT_SHOULDER, 1] = 0.75
    coords[5, RIGHT_SHOULDER, 1] = 0.75
    coords[6, LEFT_ANKLE, 1] = 2.50

    buf = RepFeatureBuffer(fps=15.0)
    for i in range(len(coords)):
        buf.push_frame(coords[i] if det[i] else None, frame_index=100 + i)

    res = buf.extract_and_clear(inflection_frame_index=115, enforce_gating=True)
    assert res.status == "ok"
    assert res.feature_vector is not None and res.feature_vector.shape == (33,)
    assert np.all(np.isfinite(res.feature_vector))
    assert res.diagnostics["frames_masked_torso_inverted"] == 1
    assert res.diagnostics["frames_masked_out_of_frame"] == 1
    assert res.features["coronal_torso_tilt_max"] <= 90.0


def test_abstention_gating_insufficient_landmarks():
    # Low visibility
    coords, det = _make_synthetic_squat_window(20, vis=0.30)
    bl = StandingBaselines(used_fallback=False)
    res_vis = extract_clean_v2_rep_features(coords, det, 10, 15.0, bl, enforce_gating=True)
    assert res_vis.status == "insufficient_landmarks"
    assert "visibility" in res_vis.reason.lower()

    # Low detection rate (< 70%)
    coords2, det2 = _make_synthetic_squat_window(20, vis=0.95)
    det2[:8] = False  # 60% detected
    res_det = extract_clean_v2_rep_features(coords2, det2, 10, 15.0, bl, enforce_gating=True)
    assert res_det.status == "insufficient_landmarks"
    assert "detection rate" in res_det.reason.lower()

    # Excessive masked inverted frames (> 30%)
    coords3, det3 = _make_synthetic_squat_window(20, vis=0.95)
    coords3[:8, LEFT_SHOULDER, 1] = 0.80
    coords3[:8, RIGHT_SHOULDER, 1] = 0.80
    res_mask = extract_clean_v2_rep_features(coords3, det3, 10, 15.0, bl, enforce_gating=True)
    assert res_mask.status == "insufficient_landmarks"
    assert "corrupted/inverted" in res_mask.reason.lower()


def test_exercise_analyzer_registry_supports_future_plugins():
    @register_analyzer
    class _DummySuryaAnalyzer(ExerciseAnalyzer):
        exercise_key = "_test_surya_slot"
        display_name = "Dummy Surya Test"
        uses_sequence_pipeline = True

        def reset(self, fps: float = 15.0) -> None:
            pass

        def process_landmarks(self, landmarks, frame_index: int, timestamp_s: float) -> FrameAnalysis:
            return FrameAnalysis(frame_index=frame_index, timestamp_s=timestamp_s, phase="pose_01", rep_count=0)

        def finalize_session(self) -> SessionSummary:
            return SessionSummary(exercise_name=self.exercise_key, total_reps=0, valid_reps=0, duration_seconds=0.0, capture_fps=15.0)

    reg = get_analyzer_registry()
    assert "_test_surya_slot" in reg
    inst = reg["_test_surya_slot"]()
    assert inst.uses_sequence_pipeline is True
    assert inst.process_landmarks(None, 0, 0.0).phase == "pose_01"
