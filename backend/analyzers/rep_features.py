"""Exact Phase 6.4 clean v2 33-feature extraction for squat repetitions.

Provides:
- `FEATURE_NAMES_V2`: exact ordered list of 33 feature names matching Phase 6.5 models.
- `StandingBaselines`: upright anthropometric reference medians (no cross-subject leakage).
- `compute_upright_baselines()`: computes robust median baselines from upright detected frames.
- `RepFeatureBuffer`: accumulates `(33, 5)` landmark frames across a live/upload repetition.
- `extract_clean_v2_rep_features()`: applies out-of-frame & torso-inversion masking,
  in-rep linear interpolation, bilateral baseline normalization, domain-aware bounds,
  and strict confidence/abstention gating (`insufficient_landmarks`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from backend.analyzers.geometry import (
    CORE_INDICES,
    EPSILON,
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LOWER_BODY_INDICES,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    compute_angle_3d,
    compute_dimensionless_jerk,
    compute_upright_coronal_tilt,
)
from backend.config import (
    MAX_MASKED_FRAME_PCT,
    MIN_MEAN_LOWER_BODY_VISIBILITY,
    MIN_VALID_DETECTION_PCT,
)

# Exact 33-feature order expected by models/mendeley_phase_6_5/*.joblib
FEATURE_NAMES_V2: List[str] = [
    "rep_duration_seconds",
    "descent_duration_seconds",
    "ascent_duration_seconds",
    "descent_ascent_ratio",
    "movement_smoothness_jerk",
    "left_knee_min_angle",
    "left_knee_max_angle",
    "left_knee_mean_angle",
    "left_knee_rom",
    "right_knee_min_angle",
    "right_knee_max_angle",
    "right_knee_mean_angle",
    "right_knee_rom",
    "mean_knee_inflection_angle",
    "mean_knee_rom",
    "left_hip_min_angle",
    "left_hip_max_angle",
    "left_hip_rom",
    "right_hip_min_angle",
    "right_hip_max_angle",
    "right_hip_rom",
    "coronal_torso_tilt_mean",
    "coronal_torso_tilt_max",
    "torso_femur_angle_inflection",
    "relative_squat_depth",
    "hip_knee_vertical_ratio_inflection",
    "valgus_ratio_baseline",
    "valgus_ratio_inflection",
    "valgus_collapse_drop",
    "knee_angle_asymmetry_mean",
    "knee_angle_asymmetry_max",
    "hip_angle_asymmetry_mean",
    "normalized_lateral_pelvic_shift",
]


@dataclass
class StandingBaselines:
    """Subject-relative upright anthropometric reference lengths in normalized coords."""

    inter_hip_width: float = 0.15
    standing_leg_len: float = 0.30
    femur_len: float = 0.17
    ankle_w_floor: float = 0.05
    med_ankle_w: float = 0.25
    n_upright_frames: int = 0
    used_fallback: bool = True


@dataclass
class RepFeatureExtractionResult:
    """Output of clean v2 feature extraction including quality/gating diagnostics."""

    status: str  # "ok" or "insufficient_landmarks"
    reason: Optional[str]
    features: Optional[Dict[str, float]]
    feature_vector: Optional[np.ndarray]  # shape (33,), float64
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def compute_upright_baselines(
    coords: np.ndarray,
    detected_mask: np.ndarray,
    min_valid_frames: int = 5,
) -> StandingBaselines:
    """Compute robust median anthropometric lengths from upright, in-frame detections."""
    valid_idx: List[int] = []
    for fi in range(len(coords)):
        if not bool(detected_mask[fi]):
            continue
        core = coords[fi, CORE_INDICES, :2]
        if np.any(np.isnan(core)) or np.any(core < -0.05) or np.any(core > 1.05):
            continue
        ms_y = 0.5 * (float(coords[fi, LEFT_SHOULDER, 1]) + float(coords[fi, RIGHT_SHOULDER, 1]))
        mh_y = 0.5 * (float(coords[fi, LEFT_HIP, 1]) + float(coords[fi, RIGHT_HIP, 1]))
        if (ms_y - mh_y) < -0.05:  # strictly upright
            valid_idx.append(fi)

    if len(valid_idx) >= min_valid_frames:
        vc = coords[valid_idx]
        med_hip_w = float(np.median(np.linalg.norm(vc[:, LEFT_HIP, :2] - vc[:, RIGHT_HIP, :2], axis=1)))
        leg_l = np.linalg.norm(vc[:, LEFT_HIP, :2] - vc[:, LEFT_ANKLE, :2], axis=1)
        leg_r = np.linalg.norm(vc[:, RIGHT_HIP, :2] - vc[:, RIGHT_ANKLE, :2], axis=1)
        med_leg = float(np.median(0.5 * (leg_l + leg_r)))
        fem_l = np.linalg.norm(vc[:, LEFT_HIP, :2] - vc[:, LEFT_KNEE, :2], axis=1)
        fem_r = np.linalg.norm(vc[:, RIGHT_HIP, :2] - vc[:, RIGHT_KNEE, :2], axis=1)
        med_fem = float(np.median(0.5 * (fem_l + fem_r)))
        med_ank_w = float(np.median(np.abs(vc[:, LEFT_ANKLE, 0] - vc[:, RIGHT_ANKLE, 0])))
        return StandingBaselines(
            inter_hip_width=max(med_hip_w, 0.05),
            standing_leg_len=max(med_leg, 0.10),
            femur_len=max(med_fem, 0.05),
            ankle_w_floor=0.05,
            med_ankle_w=max(med_ank_w, 0.05),
            n_upright_frames=len(valid_idx),
            used_fallback=False,
        )

    return StandingBaselines(n_upright_frames=len(valid_idx), used_fallback=True)


def extract_clean_v2_rep_features(
    coords_window: np.ndarray,
    detected_mask: np.ndarray,
    inflection_offset: int,
    fps: float,
    baselines: StandingBaselines,
    *,
    enforce_gating: bool = True,
    round_decimals: Optional[int] = None,
) -> RepFeatureExtractionResult:
    """Extract the exact 33 clean v2 biomechanical features from one repetition window.

    Args:
        coords_window: Array of shape `(T, 33, 5)` holding `(x, y, z, visibility, presence)`.
        detected_mask: Boolean array of shape `(T,)`.
        inflection_offset: 0-indexed frame offset of bottom inflection within `[0, T-1]`.
        fps: Effective capture framerate (> 0).
        baselines: Subject-relative `StandingBaselines`.
        enforce_gating: If True (live/upload default), abstain with `insufficient_landmarks`
            when detection rate, visibility, or masked frame ratio violate thresholds.
        round_decimals: Optional decimal rounding (None preserves full float64 precision).
    """
    rep_frames = len(coords_window)
    if rep_frames < 2 or fps <= 0:
        return RepFeatureExtractionResult(
            status="insufficient_landmarks",
            reason="Repetition window too short or invalid FPS.",
            features=None,
            feature_vector=None,
            diagnostics={"rep_frames": rep_frames, "fps": fps},
        )

    sub_coords = coords_window.astype(np.float64, copy=True)
    sub_det = np.asarray(detected_mask, dtype=bool).copy()
    valid_det_pct = float(np.mean(sub_det) * 100.0)

    # Lower-body visibility across originally detected frames
    det_lower_vis = sub_coords[sub_det][:, LOWER_BODY_INDICES, 3] if np.any(sub_det) else np.array([])
    mean_vis = float(np.nanmean(det_lower_vis)) if det_lower_vis.size > 0 else 0.0

    # Clean frame mask: detected AND in-frame AND non-inverted torso
    clean_mask = sub_det.copy()
    masked_oof = 0
    masked_inv = 0
    for f_i in range(rep_frames):
        if not clean_mask[f_i]:
            continue
        core_xy = sub_coords[f_i, CORE_INDICES, :2]
        if np.any(np.isnan(core_xy)) or np.any(core_xy < -0.05) or np.any(core_xy > 1.05):
            clean_mask[f_i] = False
            masked_oof += 1
            continue
        ms_y = 0.5 * (sub_coords[f_i, LEFT_SHOULDER, 1] + sub_coords[f_i, RIGHT_SHOULDER, 1])
        mh_y = 0.5 * (sub_coords[f_i, LEFT_HIP, 1] + sub_coords[f_i, RIGHT_HIP, 1])
        if (ms_y - mh_y) > 0.0:
            clean_mask[f_i] = False
            masked_inv += 1

    masked_total = masked_oof + masked_inv
    detected_count = int(np.sum(sub_det))
    masked_pct = float((masked_total / max(detected_count, 1)) * 100.0)

    diagnostics = {
        "rep_frames": rep_frames,
        "detected_frames": detected_count,
        "valid_detection_pct": round(valid_det_pct, 2),
        "mean_lower_body_visibility": round(mean_vis, 4),
        "frames_masked_out_of_frame": masked_oof,
        "frames_masked_torso_inverted": masked_inv,
        "masked_frame_pct": round(masked_pct, 2),
        "used_fallback_baselines": baselines.used_fallback,
    }

    if enforce_gating:
        if detected_count == 0 or not np.any(clean_mask):
            return RepFeatureExtractionResult(
                status="insufficient_landmarks",
                reason="No valid landmark frames detected during repetition.",
                features=None,
                feature_vector=None,
                diagnostics=diagnostics,
            )
        if valid_det_pct < MIN_VALID_DETECTION_PCT:
            return RepFeatureExtractionResult(
                status="insufficient_landmarks",
                reason=f"Detection rate {valid_det_pct:.1f}% below minimum {MIN_VALID_DETECTION_PCT:.0f}%.",
                features=None,
                feature_vector=None,
                diagnostics=diagnostics,
            )
        if mean_vis < MIN_MEAN_LOWER_BODY_VISIBILITY:
            return RepFeatureExtractionResult(
                status="insufficient_landmarks",
                reason=f"Lower-body visibility {mean_vis:.2f} below minimum {MIN_MEAN_LOWER_BODY_VISIBILITY:.2f}.",
                features=None,
                feature_vector=None,
                diagnostics=diagnostics,
            )
        if masked_pct > MAX_MASKED_FRAME_PCT:
            return RepFeatureExtractionResult(
                status="insufficient_landmarks",
                reason=f"Too many corrupted/inverted frames ({masked_pct:.1f}% > {MAX_MASKED_FRAME_PCT:.0f}%).",
                features=None,
                feature_vector=None,
                diagnostics=diagnostics,
            )

    # Offline fallback when gating is disabled and every frame was masked
    if not np.any(clean_mask):
        if not np.any(sub_det):
            return RepFeatureExtractionResult(
                status="insufficient_landmarks",
                reason="No detected frames available.",
                features=None,
                feature_vector=None,
                diagnostics=diagnostics,
            )
        clean_mask = sub_det.copy()

    # Linearly interpolate over missing/masked frames strictly inside this repetition
    if np.any(~clean_mask) and np.any(clean_mask):
        x_good = clean_mask.nonzero()[0]
        x_bad = (~clean_mask).nonzero()[0]
        for j in range(33):
            for k in range(3):
                sub_coords[x_bad, j, k] = np.interp(x_bad, x_good, sub_coords[x_good, j, k])

    # Clamp normalized XY to safe camera neighborhood [-0.05, 1.05]
    sub_coords[:, :, :2] = np.clip(sub_coords[:, :, :2], -0.05, 1.05)

    # Phase durations (inclusive window length T = end_frame - start_frame + 1)
    infl_offset = min(max(int(inflection_offset), 0), rep_frames - 1)
    rep_duration = rep_frames / fps
    descent_frames = max(infl_offset, 1)
    ascent_frames = max((rep_frames - 1) - infl_offset, 1)
    descent_dur = descent_frames / fps
    ascent_dur = ascent_frames / fps
    descent_ascent_ratio = float(np.clip(descent_dur / (ascent_dur + EPSILON), 0.1, 10.0))

    inter_hip_width = baselines.inter_hip_width
    standing_leg_len = baselines.standing_leg_len
    femur_len = baselines.femur_len
    ankle_w_floor = baselines.ankle_w_floor

    # Baseline valgus ratio from first clean frame in repetition window (floored)
    base_c = sub_coords[0]
    base_knee_w = abs(float(base_c[LEFT_KNEE, 0] - base_c[RIGHT_KNEE, 0]))
    base_ankle_w = max(abs(float(base_c[LEFT_ANKLE, 0] - base_c[RIGHT_ANKLE, 0])), ankle_w_floor)
    valgus_ratio_base = float(np.clip(base_knee_w / base_ankle_w, 0.0, 3.0))

    # Frame-by-frame trajectories
    lk_list, rk_list, lh_list, rh_list = [], [], [], []
    tilt_list, hip_y_list, hip_x_list, knee_y_list, valgus_list = [], [], [], [], []

    for f_i in range(rep_frames):
        c = sub_coords[f_i]
        sh_l, sh_r = c[LEFT_SHOULDER, :3], c[RIGHT_SHOULDER, :3]
        h_l, h_r = c[LEFT_HIP, :3], c[RIGHT_HIP, :3]
        k_l, k_r = c[LEFT_KNEE, :3], c[RIGHT_KNEE, :3]
        a_l, a_r = c[LEFT_ANKLE, :3], c[RIGHT_ANKLE, :3]

        mid_sh = 0.5 * (sh_l + sh_r)
        mid_h = 0.5 * (h_l + h_r)
        mid_k = 0.5 * (k_l + k_r)

        lk_list.append(compute_angle_3d(h_l, k_l, a_l))
        rk_list.append(compute_angle_3d(h_r, k_r, a_r))
        lh_list.append(compute_angle_3d(sh_l, h_l, k_l))
        rh_list.append(compute_angle_3d(sh_r, h_r, k_r))
        tilt_list.append(compute_upright_coronal_tilt(mid_sh, mid_h))

        hip_y_list.append(float(mid_h[1]))
        hip_x_list.append(float(mid_h[0]))
        knee_y_list.append(float(mid_k[1]))

        kw = abs(float(k_l[0] - k_r[0]))
        aw = max(abs(float(a_l[0] - a_r[0])), ankle_w_floor)
        valgus_list.append(float(np.clip(kw / aw, 0.0, 3.0)))

    lk_arr = np.asarray(lk_list, dtype=np.float64)
    rk_arr = np.asarray(rk_list, dtype=np.float64)
    lh_arr = np.asarray(lh_list, dtype=np.float64)
    rh_arr = np.asarray(rh_list, dtype=np.float64)
    tilt_arr = np.asarray(tilt_list, dtype=np.float64)
    hip_y_arr = np.asarray(hip_y_list, dtype=np.float64)
    hip_x_arr = np.asarray(hip_x_list, dtype=np.float64)
    knee_y_arr = np.asarray(knee_y_list, dtype=np.float64)
    valgus_arr = np.asarray(valgus_list, dtype=np.float64)
    mean_knee_arr = 0.5 * (lk_arr + rk_arr)

    relative_depth = float(np.clip(np.ptp(hip_y_arr) / standing_leg_len, 0.0, 2.0))
    hip_knee_ratio_infl = float(np.clip((knee_y_arr[infl_offset] - hip_y_arr[infl_offset]) / femur_len, -1.5, 2.0))
    valgus_infl = float(valgus_arr[infl_offset])
    valgus_drop = float(valgus_ratio_base - valgus_infl)

    c_infl = sub_coords[infl_offset]
    mid_sh_infl = 0.5 * (c_infl[LEFT_SHOULDER, :3] + c_infl[RIGHT_SHOULDER, :3])
    mid_h_infl = 0.5 * (c_infl[LEFT_HIP, :3] + c_infl[RIGHT_HIP, :3])
    mid_k_infl = 0.5 * (c_infl[LEFT_KNEE, :3] + c_infl[RIGHT_KNEE, :3])
    torso_femur_infl = compute_angle_3d(mid_sh_infl, mid_h_infl, mid_k_infl)

    knee_asym = np.abs(lk_arr - rk_arr)
    hip_asym = np.abs(lh_arr - rh_arr)
    pelvic_shift = float(np.clip(np.ptp(hip_x_arr) / inter_hip_width, 0.0, 3.0))
    jerk_metric = compute_dimensionless_jerk(hip_y_arr, fps)

    raw_features: Dict[str, float] = {
        "rep_duration_seconds": float(rep_duration),
        "descent_duration_seconds": float(descent_dur),
        "ascent_duration_seconds": float(ascent_dur),
        "descent_ascent_ratio": descent_ascent_ratio,
        "movement_smoothness_jerk": jerk_metric,
        "left_knee_min_angle": float(np.min(lk_arr)),
        "left_knee_max_angle": float(np.max(lk_arr)),
        "left_knee_mean_angle": float(np.mean(lk_arr)),
        "left_knee_rom": float(np.ptp(lk_arr)),
        "right_knee_min_angle": float(np.min(rk_arr)),
        "right_knee_max_angle": float(np.max(rk_arr)),
        "right_knee_mean_angle": float(np.mean(rk_arr)),
        "right_knee_rom": float(np.ptp(rk_arr)),
        "mean_knee_inflection_angle": float(mean_knee_arr[infl_offset]),
        "mean_knee_rom": float(np.ptp(mean_knee_arr)),
        "left_hip_min_angle": float(np.min(lh_arr)),
        "left_hip_max_angle": float(np.max(lh_arr)),
        "left_hip_rom": float(np.ptp(lh_arr)),
        "right_hip_min_angle": float(np.min(rh_arr)),
        "right_hip_max_angle": float(np.max(rh_arr)),
        "right_hip_rom": float(np.ptp(rh_arr)),
        "coronal_torso_tilt_mean": float(np.mean(np.abs(tilt_arr))),
        "coronal_torso_tilt_max": float(np.max(np.abs(tilt_arr))),
        "torso_femur_angle_inflection": float(torso_femur_infl),
        "relative_squat_depth": relative_depth,
        "hip_knee_vertical_ratio_inflection": hip_knee_ratio_infl,
        "valgus_ratio_baseline": valgus_ratio_base,
        "valgus_ratio_inflection": valgus_infl,
        "valgus_collapse_drop": valgus_drop,
        "knee_angle_asymmetry_mean": float(np.mean(knee_asym)),
        "knee_angle_asymmetry_max": float(np.max(knee_asym)),
        "hip_angle_asymmetry_mean": float(np.mean(hip_asym)),
        "normalized_lateral_pelvic_shift": pelvic_shift,
    }

    if round_decimals is not None:
        features = {k: round(raw_features[k], round_decimals) for k in FEATURE_NAMES_V2}
    else:
        features = {k: raw_features[k] for k in FEATURE_NAMES_V2}

    vec = np.array([features[k] for k in FEATURE_NAMES_V2], dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        return RepFeatureExtractionResult(
            status="insufficient_landmarks",
            reason="Non-finite feature value produced during extraction.",
            features=None,
            feature_vector=None,
            diagnostics=diagnostics,
        )

    return RepFeatureExtractionResult(
        status="ok",
        reason=None,
        features=features,
        feature_vector=vec,
        diagnostics=diagnostics,
    )


class RepFeatureBuffer:
    """Rolling per-session buffer collecting `(33, 5)` landmark frames per repetition."""

    MAX_CALIBRATION_FRAMES = 150

    def __init__(self, fps: float = 15.0, max_calibration_frames: int = MAX_CALIBRATION_FRAMES) -> None:
        self.fps = float(fps)
        self.max_calibration_frames = max(10, int(max_calibration_frames))
        self._frames: List[np.ndarray] = []
        self._detected: List[bool] = []
        self._frame_indices: List[int] = []
        self._calibration_frames: Deque[np.ndarray] = deque(maxlen=self.max_calibration_frames)
        self._calibration_detected: Deque[bool] = deque(maxlen=self.max_calibration_frames)

    def reset(self, fps: Optional[float] = None, *, clear_calibration: bool = False) -> None:
        if fps is not None:
            self.fps = float(fps)
        self._frames.clear()
        self._detected.clear()
        self._frame_indices.clear()
        if clear_calibration:
            self._calibration_frames.clear()
            self._calibration_detected.clear()

    def push_calibration_frame(self, landmarks: Optional[np.ndarray]) -> None:
        """Record a bounded rolling calibration frame without growing the rep window."""
        if landmarks is None:
            return
        arr = np.asarray(landmarks, dtype=np.float32)
        if arr.shape != (33, 5):
            raise ValueError(f"Expected landmarks shape (33, 5), got {arr.shape}")
        self._calibration_frames.append(arr.copy())
        self._calibration_detected.append(True)

    def push_frame(self, landmarks: Optional[np.ndarray], frame_index: int) -> None:
        """Append one frame (`(33, 5)` array or None if no pose detected)."""
        if landmarks is None:
            self._frames.append(np.full((33, 5), np.nan, dtype=np.float32))
            self._detected.append(False)
            self._calibration_frames.append(np.full((33, 5), np.nan, dtype=np.float32))
            self._calibration_detected.append(False)
        else:
            arr = np.asarray(landmarks, dtype=np.float32)
            if arr.shape != (33, 5):
                raise ValueError(f"Expected landmarks shape (33, 5), got {arr.shape}")
            self._frames.append(arr.copy())
            self._detected.append(True)
            self._calibration_frames.append(arr.copy())
            self._calibration_detected.append(True)
        self._frame_indices.append(int(frame_index))

    def current_baselines(self) -> StandingBaselines:
        if not self._calibration_frames:
            return StandingBaselines()
        return compute_upright_baselines(
            np.stack(list(self._calibration_frames), axis=0),
            np.asarray(list(self._calibration_detected), dtype=bool),
        )

    def extract_and_clear(
        self,
        inflection_frame_index: Optional[int] = None,
        *,
        baselines: Optional[StandingBaselines] = None,
        enforce_gating: bool = True,
    ) -> RepFeatureExtractionResult:
        """Extract clean v2 features for the buffered rep and reset the rep window."""
        if len(self._frames) < 2:
            self.reset()
            return RepFeatureExtractionResult(
                status="insufficient_landmarks",
                reason="Fewer than 2 frames buffered for repetition.",
                features=None,
                feature_vector=None,
            )

        coords_win = np.stack(self._frames, axis=0)
        det_win = np.asarray(self._detected, dtype=bool)
        if inflection_frame_index is not None and inflection_frame_index in self._frame_indices:
            infl_offset = self._frame_indices.index(inflection_frame_index)
        else:
            # Estimate inflection as frame of maximum mid-hip y (lowest physical point)
            hip_y = 0.5 * (coords_win[:, LEFT_HIP, 1] + coords_win[:, RIGHT_HIP, 1])
            infl_offset = int(np.nanargmax(hip_y)) if np.any(np.isfinite(hip_y)) else len(coords_win) // 2

        eff_baselines = baselines or self.current_baselines()
        result = extract_clean_v2_rep_features(
            coords_window=coords_win,
            detected_mask=det_win,
            inflection_offset=infl_offset,
            fps=self.fps,
            baselines=eff_baselines,
            enforce_gating=enforce_gating,
        )
        self.reset()
        return result
