"""Phase 8: Surya Namaskar 12-Pose Geometric Verifier & Ordered Sequence FSM.

Explicitly NOT a trained ML classifier or clinical device. Does NOT reuse the
squat ML models (`soft_voting_svm_rf` / `random_forest_tuned`). Uses normalized
MediaPipe 33-landmark 3D joint angles, torso orientation relative to vertical,
and relative segment heights to verify each of the 12 traditional poses in order
with hold-duration smoothing, hysteresis, and out-of-order rejection.

Structured via `ExerciseAnalyzer` (`uses_sequence_pipeline = True`) so future
licensed, participant-grouped Surya Namaskar datasets can upgrade the pose
verifier into a supervised sequence model without changing the API or UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.analyzers.base import (
    ExerciseAnalyzer,
    FrameAnalysis,
    RepResult,
    SessionSummary,
    register_analyzer,
)
from backend.analyzers.geometry import (
    EPSILON,
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    compute_angle_3d,
)

LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
NOSE = 0

SURYA_DISCLAIMER = (
    "Geometric pose verifier (rule-based) — not a clinically validated device "
    "or trained ML pose classifier."
)


@dataclass(frozen=True)
class SuryaPoseDef:
    """Metadata for one step (1..12) in the traditional Surya Namaskar flow."""

    step: int  # 1..12
    pose_key: str
    sanskrit_name: str
    english_name: str
    side_note: Optional[str] = None
    cue_hint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "pose_key": self.pose_key,
            "sanskrit_name": self.sanskrit_name,
            "english_name": self.english_name,
            "side_note": self.side_note,
            "cue_hint": self.cue_hint,
        }


SURYA_SEQUENCE: List[SuryaPoseDef] = [
    SuryaPoseDef(1, "pranamasana", "Pranamasana", "Prayer Pose", cue_hint="Stand tall, palms together at chest."),
    SuryaPoseDef(2, "hastauttanasana", "Hastauttanasana", "Raised Arms Pose", cue_hint="Reach arms overhead with upright spine."),
    SuryaPoseDef(3, "hastapadasana", "Hastapadasana", "Standing Forward Bend", cue_hint="Hinge at hips, hands toward feet."),
    SuryaPoseDef(4, "ashwa_sanchalanasana", "Ashwa Sanchalanasana", "Equestrian Pose", "Right leg back", cue_hint="Step right leg back into a low lunge."),
    SuryaPoseDef(5, "dandasana", "Dandasana", "Plank Pose", cue_hint="Hold a straight horizontal body line."),
    SuryaPoseDef(6, "ashtanga_namaskara", "Ashtanga Namaskara", "Eight-Limbed Salute", cue_hint="Lower knees, chest, and chin; bend elbows."),
    SuryaPoseDef(7, "bhujangasana", "Bhujangasana", "Cobra Pose", cue_hint="Lift chest upward while hips stay low."),
    SuryaPoseDef(8, "adho_mukha_svanasana", "Adho Mukha Svanasana", "Downward-Facing Dog", cue_hint="Push hips high into an inverted V."),
    SuryaPoseDef(9, "ashwa_sanchalanasana", "Ashwa Sanchalanasana", "Equestrian Pose", "Left leg back", cue_hint="Step forward into a low lunge (alternate leg)."),
    SuryaPoseDef(10, "hastapadasana", "Hastapadasana", "Standing Forward Bend", cue_hint="Bring feet together, fold forward."),
    SuryaPoseDef(11, "hastauttanasana", "Hastauttanasana", "Raised Arms Pose", cue_hint="Rise up, reach arms overhead."),
    SuryaPoseDef(12, "pranamasana", "Pranamasana", "Prayer Pose", cue_hint="Bring palms back to chest to finish round."),
]


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _score_band(value: float, low: float, high: float, margin: float) -> float:
    """1.0 inside [low, high], linear ramp down to 0.0 over `margin` outside."""
    if low <= value <= high:
        return 1.0
    if value < low:
        return _clamp01(1.0 - (low - value) / max(margin, EPSILON))
    return _clamp01(1.0 - (value - high) / max(margin, EPSILON))


def _score_min(value: float, target_min: float, margin: float) -> float:
    if value >= target_min:
        return 1.0
    return _clamp01(1.0 - (target_min - value) / max(margin, EPSILON))


def _score_max(value: float, target_max: float, margin: float) -> float:
    if value <= target_max:
        return 1.0
    return _clamp01(1.0 - (value - target_max) / max(margin, EPSILON))


def _point_to_line_dist_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b[:2] - a[:2]
    denom = float(np.linalg.norm(ab))
    if denom < EPSILON:
        return 0.0
    ap = p[:2] - a[:2]
    cross = abs(float(ab[0] * ap[1] - ab[1] * ap[0]))
    return cross / denom


def extract_surya_features(lm: np.ndarray) -> Dict[str, float]:
    """Extract normalized 3D joint-angle & body-orientation features from `(33, 5)` landmarks."""
    sh_l, sh_r = lm[LEFT_SHOULDER, :3].astype(np.float64), lm[RIGHT_SHOULDER, :3].astype(np.float64)
    el_l, el_r = lm[LEFT_ELBOW, :3].astype(np.float64), lm[RIGHT_ELBOW, :3].astype(np.float64)
    wr_l, wr_r = lm[LEFT_WRIST, :3].astype(np.float64), lm[RIGHT_WRIST, :3].astype(np.float64)
    hi_l, hi_r = lm[LEFT_HIP, :3].astype(np.float64), lm[RIGHT_HIP, :3].astype(np.float64)
    kn_l, kn_r = lm[LEFT_KNEE, :3].astype(np.float64), lm[RIGHT_KNEE, :3].astype(np.float64)
    an_l, an_r = lm[LEFT_ANKLE, :3].astype(np.float64), lm[RIGHT_ANKLE, :3].astype(np.float64)

    mid_sh = 0.5 * (sh_l + sh_r)
    mid_el = 0.5 * (el_l + el_r)
    mid_wr = 0.5 * (wr_l + wr_r)
    mid_hi = 0.5 * (hi_l + hi_r)
    mid_kn = 0.5 * (kn_l + kn_r)
    mid_an = 0.5 * (an_l + an_r)

    torso_len = max(float(np.linalg.norm(mid_sh[:2] - mid_hi[:2])), 0.05)

    # Pick more visible side for sagittal torso/arm/hip angles
    l_vis = float(lm[LEFT_SHOULDER, 3] + lm[LEFT_HIP, 3] + lm[LEFT_KNEE, 3])
    r_vis = float(lm[RIGHT_SHOULDER, 3] + lm[RIGHT_HIP, 3] + lm[RIGHT_KNEE, 3])
    if l_vis >= r_vis:
        sh_a, el_a, wr_a, hi_a, kn_a, an_a = sh_l, el_l, wr_l, hi_l, kn_l, an_l
    else:
        sh_a, el_a, wr_a, hi_a, kn_a, an_a = sh_r, el_r, wr_r, hi_r, kn_r, an_r

    # 3D angles (degrees)
    shoulder_angle = compute_angle_3d(hi_a, sh_a, el_a)
    elbow_angle = compute_angle_3d(sh_a, el_a, wr_a)
    hip_angle = compute_angle_3d(sh_a, hi_a, kn_a)
    lk_angle = compute_angle_3d(hi_l, kn_l, an_l)
    rk_angle = compute_angle_3d(hi_r, kn_r, an_r)
    mean_knee = 0.5 * (lk_angle + rk_angle)
    min_knee = min(lk_angle, rk_angle)
    max_knee = max(lk_angle, rk_angle)
    body_line = compute_angle_3d(mid_sh, mid_hi, mid_an)

    # Torso vector angle relative to upward vertical [0, -1] (0=upright, 90=horizontal, 180=inverted)
    torso_vec = mid_sh[:2] - mid_hi[:2]
    tv_norm = float(np.linalg.norm(torso_vec))
    if tv_norm < EPSILON:
        torso_vert = 0.0
    else:
        cos_v = max(-1.0, min(1.0, float(-torso_vec[1] / tv_norm)))
        torso_vert = float(math.degrees(math.acos(cos_v)))

    # Relative heights & distances normalized by torso_len (image y increases downward)
    chest_pt = 0.65 * mid_sh + 0.35 * mid_hi
    wrist_above_shoulder = float((mid_sh[1] - mid_wr[1]) / torso_len)
    wrist_to_chest_dist = float(np.linalg.norm(mid_wr[:2] - chest_pt[:2]) / torso_len)
    hand_proximity = float(np.linalg.norm(wr_l[:2] - wr_r[:2]) / torso_len)
    hip_above_shoulder = float((mid_sh[1] - mid_hi[1]) / torso_len)
    hip_above_ankle = float((mid_an[1] - mid_hi[1]) / torso_len)
    wrist_to_ankle_x = float(abs(mid_wr[0] - mid_an[0]) / torso_len)
    wrist_below_ankle = float((mid_wr[1] - mid_an[1]) / torso_len)  # ~0 when hands touch floor near feet
    ankle_spread_x = float(abs(an_l[0] - an_r[0]) / torso_len)
    hip_line_dev = float(_point_to_line_dist_2d(mid_hi, mid_sh, mid_an) / torso_len)
    shoulder_above_hip = float((mid_hi[1] - mid_sh[1]) / torso_len)

    return {
        "torso_len": torso_len,
        "torso_vert": torso_vert,
        "shoulder_angle": shoulder_angle,
        "elbow_angle": elbow_angle,
        "hip_angle": hip_angle,
        "mean_knee": mean_knee,
        "min_knee": min_knee,
        "max_knee": max_knee,
        "body_line": body_line,
        "wrist_above_shoulder": wrist_above_shoulder,
        "wrist_to_chest_dist": wrist_to_chest_dist,
        "hand_proximity": hand_proximity,
        "hip_above_shoulder": hip_above_shoulder,
        "hip_above_ankle": hip_above_ankle,
        "shoulder_above_hip": shoulder_above_hip,
        "wrist_to_ankle_x": wrist_to_ankle_x,
        "wrist_below_ankle": wrist_below_ankle,
        "ankle_spread_x": ankle_spread_x,
        "hip_line_dev": hip_line_dev,
        "mid_el_y": float(mid_el[1]),
        "mid_kn_y": float(mid_kn[1]),
    }


def _verify_pranamasana(f: Dict[str, float]) -> Tuple[float, List[str]]:
    cues: List[str] = []
    s_upright = _score_max(f["torso_vert"], 25.0, 20.0)
    s_knee = _score_min(f["mean_knee"], 155.0, 25.0)
    s_hands = _score_max(f["hand_proximity"], 0.35, 0.35)
    s_chest = _score_max(f["wrist_to_chest_dist"], 0.55, 0.45)
    if s_upright < 0.7:
        cues.append("Stand upright with shoulders stacked over hips.")
    if s_hands < 0.7:
        cues.append("Bring palms closer together.")
    if s_chest < 0.7:
        cues.append("Hold palms near heart center.")
    base = 0.35 * s_upright + 0.15 * s_knee + 0.25 * s_hands + 0.25 * s_chest
    # Must be genuinely upright to register meaningful Prayer Pose confidence
    score = base * (0.15 + 0.85 * s_upright)
    return score, cues


def _verify_hastauttanasana(f: Dict[str, float]) -> Tuple[float, List[str]]:
    cues: List[str] = []
    s_upright = _score_max(f["torso_vert"], 42.0, 25.0)
    s_knee = _score_min(f["mean_knee"], 150.0, 25.0)
    s_arms_up = _score_min(f["wrist_above_shoulder"], 0.45, 0.40)
    s_elbow = _score_min(f["elbow_angle"], 140.0, 35.0)
    if s_arms_up < 0.7:
        cues.append("Reach arms fully overhead.")
    if s_elbow < 0.7:
        cues.append("Lengthen through your elbows.")
    if s_knee < 0.7:
        cues.append("Keep legs straight and engaged.")
    score = 0.20 * s_upright + 0.20 * s_knee + 0.40 * s_arms_up + 0.20 * s_elbow
    return score, cues


def _verify_hastapadasana(f: Dict[str, float]) -> Tuple[float, List[str]]:
    cues: List[str] = []
    s_fold = _score_min(f["torso_vert"], 115.0, 30.0)
    s_hip_hi = _score_min(f["hip_above_shoulder"], 0.30, 0.35)
    s_knee = _score_min(f["mean_knee"], 140.0, 30.0)
    s_narrow = _score_max(f["ankle_spread_x"], 0.65, 0.40)
    s_hands_near = _score_max(f["wrist_to_ankle_x"], 0.65, 0.45)
    if s_fold < 0.7:
        cues.append("Fold deeper from the hip crease.")
    if s_hands_near < 0.7:
        cues.append("Bring hands closer toward your feet.")
    if s_knee < 0.7:
        cues.append("Soften knees minimally while lengthening hamstrings.")
    score = 0.25 * s_fold + 0.20 * s_hip_hi + 0.15 * s_knee + 0.15 * s_narrow + 0.25 * s_hands_near
    return score, cues


def _verify_ashwa_sanchalanasana(f: Dict[str, float]) -> Tuple[float, List[str]]:
    cues: List[str] = []
    s_lunge_w = _score_min(f["ankle_spread_x"], 0.70, 0.40)
    s_front_knee = _score_max(f["min_knee"], 125.0, 30.0)
    s_torso = _score_band(f["torso_vert"], 5.0, 72.0, 25.0)
    s_hip_low = _score_max(f["hip_above_shoulder"], 0.05, 0.30)
    if s_lunge_w < 0.7:
        cues.append("Step back leg farther for a longer lunge.")
    if s_front_knee < 0.7:
        cues.append("Bend the front knee toward ~90°.")
    if s_torso < 0.7:
        cues.append("Lift your chest softly in the lunge.")
    score = 0.30 * s_lunge_w + 0.30 * s_front_knee + 0.20 * s_torso + 0.20 * s_hip_low
    return score, cues


def _verify_dandasana(f: Dict[str, float]) -> Tuple[float, List[str]]:
    cues: List[str] = []
    s_horiz = _score_band(f["torso_vert"], 62.0, 118.0, 22.0)
    s_line = _score_min(f["body_line"], 152.0, 25.0)
    s_dev = _score_max(f["hip_line_dev"], 0.32, 0.30)
    s_elbow = _score_min(f["elbow_angle"], 145.0, 30.0)
    s_knee = _score_min(f["mean_knee"], 150.0, 25.0)
    if s_line < 0.7 or s_dev < 0.7:
        cues.append("Keep hips level — avoid sagging or piking.")
    if s_elbow < 0.7:
        cues.append("Press through straight arms.")
    if s_horiz < 0.7:
        cues.append("Align shoulders directly over wrists horizontally.")
    score = 0.25 * s_horiz + 0.25 * s_line + 0.15 * s_dev + 0.20 * s_elbow + 0.15 * s_knee
    return score, cues


def _verify_ashtanga_namaskara(f: Dict[str, float]) -> Tuple[float, List[str]]:
    cues: List[str] = []
    s_horiz = _score_band(f["torso_vert"], 55.0, 128.0, 25.0)
    s_elbow_bent = _score_max(f["elbow_angle"], 125.0, 25.0)
    s_knee_bent = _score_max(f["mean_knee"], 148.0, 25.0)
    s_piked = _score_max(f["body_line"], 156.0, 22.0)
    if s_elbow_bent < 0.7:
        cues.append("Bend elbows close to the ribcage.")
    if s_knee_bent < 0.7:
        cues.append("Lower knees gently to the mat.")
    if s_piked < 0.7:
        cues.append("Keep hips slightly lifted above chest.")
    score = 0.20 * s_horiz + 0.35 * s_elbow_bent + 0.25 * s_knee_bent + 0.20 * s_piked
    return score, cues


def _verify_bhujangasana(f: Dict[str, float]) -> Tuple[float, List[str]]:
    cues: List[str] = []
    s_chest_lift = _score_band(f["torso_vert"], 15.0, 78.0, 22.0)
    s_hip_low = _score_max(f["hip_above_shoulder"], -0.25, 0.30)
    s_knee_ext = _score_min(f["mean_knee"], 145.0, 28.0)
    s_narrow = _score_max(f["ankle_spread_x"], 0.70, 0.40)
    if s_chest_lift < 0.7:
        cues.append("Lift your chest gently while keeping shoulders relaxed.")
    if s_hip_low < 0.7:
        cues.append("Keep hips resting low toward the mat.")
    if s_knee_ext < 0.7:
        cues.append("Extend legs long behind you.")
    score = 0.30 * s_chest_lift + 0.30 * s_hip_low + 0.20 * s_knee_ext + 0.20 * s_narrow
    return score, cues


def _verify_adho_mukha_svanasana(f: Dict[str, float]) -> Tuple[float, List[str]]:
    cues: List[str] = []
    s_inv = _score_min(f["torso_vert"], 108.0, 28.0)
    s_hip_hi = _score_min(f["hip_above_shoulder"], 0.32, 0.30)
    s_hip_v = _score_band(f["hip_angle"], 55.0, 122.0, 25.0)
    s_base = _score_min(f["wrist_to_ankle_x"], 0.75, 0.45)
    s_elbow = _score_min(f["elbow_angle"], 140.0, 30.0)
    if s_hip_hi < 0.7:
        cues.append("Press hips up and back toward the ceiling.")
    if s_base < 0.7:
        cues.append("Lengthen stance between hands and feet.")
    if s_elbow < 0.7:
        cues.append("Straighten arms and press evenly through palms.")
    score = 0.20 * s_inv + 0.20 * s_hip_hi + 0.20 * s_hip_v + 0.25 * s_base + 0.15 * s_elbow
    return score, cues


POSE_VERIFIERS: Dict[str, Callable[[Dict[str, float]], Tuple[float, List[str]]]] = {
    "pranamasana": _verify_pranamasana,
    "hastauttanasana": _verify_hastauttanasana,
    "hastapadasana": _verify_hastapadasana,
    "ashwa_sanchalanasana": _verify_ashwa_sanchalanasana,
    "dandasana": _verify_dandasana,
    "ashtanga_namaskara": _verify_ashtanga_namaskara,
    "bhujangasana": _verify_bhujangasana,
    "adho_mukha_svanasana": _verify_adho_mukha_svanasana,
}


def score_all_poses(features: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """Compute geometric confidence `[0, 1]` and cues for every distinct Surya pose."""
    scores: Dict[str, float] = {}
    cues_map: Dict[str, List[str]] = {}
    for key, fn in POSE_VERIFIERS.items():
        sc, cs = fn(features)
        scores[key] = round(sc, 4)
        cues_map[key] = cs
    return scores, cues_map


@register_analyzer
class SuryaNamaskarAnalyzer(ExerciseAnalyzer):
    """Ordered 12-pose Surya Namaskar geometric verifier & sequence FSM."""

    exercise_key = "surya_namaskar"
    display_name = "Surya Namaskar (12-Pose Flow)"
    supported_modes = ["webcam", "upload"]
    uses_sequence_pipeline = True

    def __init__(
        self,
        *,
        entry_threshold: float = 0.62,
        hold_threshold: float = 0.48,
        hold_seconds: float = 0.60,
        max_grace_frames: int = 2,
        min_landmark_visibility: float = 0.45,
    ) -> None:
        self.entry_threshold = entry_threshold
        self.hold_threshold = hold_threshold
        self.hold_seconds = hold_seconds
        self.max_grace_frames = max_grace_frames
        self.min_landmark_visibility = min_landmark_visibility
        self.reset(fps=15.0)

    def reset(self, fps: float = 15.0) -> None:
        self.fps = float(fps) if fps and fps > 0 else 15.0
        self.expected_idx: int = 0  # 0..11 (displays step 1..12)
        self.holding: bool = False
        self.hold_start_ts: float = 0.0
        self.hold_elapsed_s: float = 0.0
        self.grace_count: int = 0
        self.completed_rounds: int = 0
        self.completed_steps_log: List[RepResult] = []
        self.last_detected_pose: Optional[str] = None
        self.first_ts: Optional[float] = None
        self.last_ts: float = 0.0
        self.frames_seen: int = 0
        self.frames_detected: int = 0
        self.conf_history_sum: float = 0.0
        self.conf_history_n: int = 0

    def process_landmarks(
        self,
        landmarks: Optional[np.ndarray],
        frame_index: int,
        timestamp_s: float,
    ) -> FrameAnalysis:
        self.frames_seen += 1
        if self.first_ts is None:
            self.first_ts = timestamp_s
        self.last_ts = timestamp_s

        expected_pose = SURYA_SEQUENCE[self.expected_idx]
        next_pose = SURYA_SEQUENCE[(self.expected_idx + 1) % 12]

        if landmarks is None or landmarks.shape != (33, 5):
            return FrameAnalysis(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                phase=f"pose_{expected_pose.step:02d}_{expected_pose.pose_key}",
                rep_count=self.completed_rounds,
                cues=["Ensure full body is visible in frame."],
                metrics={
                    "landmarks_detected": False,
                    "expected_step": expected_pose.step,
                    "expected_pose": expected_pose.to_dict(),
                    "next_pose": next_pose.to_dict(),
                    "detected_pose_key": None,
                    "expected_confidence": 0.0,
                    "hold_progress": 0.0,
                    "completed_rounds": self.completed_rounds,
                    "out_of_order_warning": None,
                    "disclaimer": SURYA_DISCLAIMER,
                },
            )

        # Visibility guard
        core_vis = [float(landmarks[i, 3]) for i in (11, 12, 23, 24, 25, 26, 27, 28)]
        mean_vis = sum(core_vis) / len(core_vis)
        if mean_vis < self.min_landmark_visibility:
            return FrameAnalysis(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                phase=f"pose_{expected_pose.step:02d}_{expected_pose.pose_key}",
                rep_count=self.completed_rounds,
                cues=["Adjust camera distance/lighting — body partially occluded."],
                metrics={
                    "landmarks_detected": True,
                    "mean_visibility": round(mean_vis, 3),
                    "expected_step": expected_pose.step,
                    "expected_pose": expected_pose.to_dict(),
                    "next_pose": next_pose.to_dict(),
                    "detected_pose_key": None,
                    "expected_confidence": 0.0,
                    "hold_progress": round(min(1.0, self.hold_elapsed_s / max(self.hold_seconds, EPSILON)), 3),
                    "completed_rounds": self.completed_rounds,
                    "out_of_order_warning": None,
                    "disclaimer": SURYA_DISCLAIMER,
                },
            )

        self.frames_detected += 1
        feats = extract_surya_features(landmarks)
        scores, cues_map = score_all_poses(feats)

        exp_conf = scores[expected_pose.pose_key]
        best_key, best_conf = max(scores.items(), key=lambda kv: kv[1])
        self.last_detected_pose = best_key
        out_of_order_warning: Optional[str] = None
        completed_step_result: Optional[RepResult] = None
        cues: List[str] = []

        # Ordered sequence FSM with hold smoothing & hysteresis
        if not self.holding:
            if exp_conf >= self.entry_threshold:
                self.holding = True
                self.hold_start_ts = timestamp_s
                self.hold_elapsed_s = 0.0
                self.grace_count = 0
                self.conf_history_sum = exp_conf
                self.conf_history_n = 1
                cues.append(f"Hold {expected_pose.sanskrit_name} ({expected_pose.english_name})")
            elif best_key != expected_pose.pose_key and best_conf >= 0.72 and exp_conf < self.hold_threshold:
                out_of_order_warning = (
                    f"Detected {best_key.replace('_', ' ').title()} ({best_conf:.2f}) — "
                    f"expected Pose {expected_pose.step}: {expected_pose.sanskrit_name}."
                )
                cues.append(out_of_order_warning)
            else:
                cues.extend(cues_map[expected_pose.pose_key][:2] or [expected_pose.cue_hint])
        else:
            if exp_conf >= self.hold_threshold:
                self.grace_count = 0
                self.hold_elapsed_s = max(timestamp_s - self.hold_start_ts, 0.0)
                self.conf_history_sum += exp_conf
                self.conf_history_n += 1
                cues.extend(cues_map[expected_pose.pose_key][:1] or [f"Holding {expected_pose.sanskrit_name}..."])
            else:
                self.grace_count += 1
                if self.grace_count > self.max_grace_frames:
                    # Drop hold cleanly on sustained loss
                    self.holding = False
                    self.hold_elapsed_s = 0.0
                    self.grace_count = 0
                    self.conf_history_sum = 0.0
                    self.conf_history_n = 0
                    cues.append(f"Re-align into {expected_pose.sanskrit_name}.")

            if self.holding and self.hold_elapsed_s >= self.hold_seconds:
                avg_conf = self.conf_history_sum / max(self.conf_history_n, 1)
                step_num = len(self.completed_steps_log) + 1
                completed_step_result = RepResult(
                    rep_number=step_num,
                    exercise_name=self.exercise_key,
                    start_frame=frame_index,
                    inflection_frame=frame_index,
                    end_frame=frame_index,
                    duration_seconds=round(self.hold_elapsed_s, 3),
                    min_primary_angle=round(feats["torso_vert"], 1),
                    depth_quality=expected_pose.sanskrit_name,
                    warnings=list(cues_map[expected_pose.pose_key]),
                    features=None,
                    ml_result={
                        "status": "unavailable",
                        "model_key": "geometric_rule_verifier",
                        "model_version": "surya_geom_v1",
                        "prob_good": round(avg_conf, 4),
                        "label": "good" if avg_conf >= 0.70 else "bad",
                        "confidence_flag": "normal",
                        "reason": "Rule-based geometric verification (not a trained ML classifier).",
                        "disclaimer": SURYA_DISCLAIMER,
                    },
                    extra={
                        "pose_step": expected_pose.step,
                        "pose_key": expected_pose.pose_key,
                        "english_name": expected_pose.english_name,
                        "round_number": self.completed_rounds + 1,
                        "avg_pose_confidence": round(avg_conf, 4),
                    },
                )
                self.completed_steps_log.append(completed_step_result)

                # Advance ordered sequence
                if self.expected_idx == 11:
                    self.completed_rounds += 1
                    cues = [f"Round {self.completed_rounds} complete! Ready for Pranamasana."]
                    self.expected_idx = 0
                else:
                    self.expected_idx += 1
                    nxt = SURYA_SEQUENCE[self.expected_idx]
                    cues = [f"Verified Pose {expected_pose.step}. Next: {nxt.sanskrit_name}."]

                # Reset hold state
                self.holding = False
                self.hold_elapsed_s = 0.0
                self.grace_count = 0
                self.conf_history_sum = 0.0
                self.conf_history_n = 0

        cur_expected = SURYA_SEQUENCE[self.expected_idx]
        cur_next = SURYA_SEQUENCE[(self.expected_idx + 1) % 12]
        hold_progress = min(1.0, self.hold_elapsed_s / max(self.hold_seconds, EPSILON))

        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            phase=f"pose_{cur_expected.step:02d}_{cur_expected.pose_key}",
            rep_count=self.completed_rounds,
            primary_angle_deg=round(feats["torso_vert"], 1),
            cues=cues,
            metrics={
                "landmarks_detected": True,
                "mean_visibility": round(mean_vis, 3),
                "expected_step": cur_expected.step,
                "expected_pose": cur_expected.to_dict(),
                "next_pose": cur_next.to_dict(),
                "detected_pose_key": best_key,
                "detected_confidence": best_conf,
                "expected_confidence": exp_conf,
                "all_pose_scores": scores,
                "alignment_warnings": cues_map[cur_expected.pose_key],
                "hold_progress": round(hold_progress, 3),
                "hold_elapsed_s": round(self.hold_elapsed_s, 3),
                "hold_target_s": self.hold_seconds,
                "completed_rounds": self.completed_rounds,
                "completed_steps_in_round": self.expected_idx,
                "out_of_order_warning": out_of_order_warning,
                "torso_vertical_deg": round(feats["torso_vert"], 1),
                "disclaimer": SURYA_DISCLAIMER,
            },
            completed_rep=completed_step_result,
        )

    def finalize_session(self) -> SessionSummary:
        duration = max(self.last_ts - (self.first_ts or 0.0), 0.0)
        effective_fps = (
            self.frames_seen / duration if duration > 0.5 and self.frames_seen > 1 else self.fps
        )
        return SessionSummary(
            exercise_name=self.exercise_key,
            total_reps=self.completed_rounds,
            valid_reps=len(self.completed_steps_log),
            duration_seconds=round(duration, 2),
            capture_fps=round(effective_fps, 2),
            reps=list(self.completed_steps_log),
            metadata={
                "verifier_type": "geometric_rule_based_not_ml",
                "frames_seen": self.frames_seen,
                "frames_detected": self.frames_detected,
                "completed_rounds": self.completed_rounds,
                "verified_pose_steps": len(self.completed_steps_log),
                "final_expected_step": SURYA_SEQUENCE[self.expected_idx].step,
                "sequence_definition": [p.to_dict() for p in SURYA_SEQUENCE],
                "disclaimer": SURYA_DISCLAIMER,
            },
        )

    def analyze_video_file(self, video_path: str, pose_service: Any) -> SessionSummary:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            raise ValueError("Unable to decode video file.")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.0 or not math.isfinite(fps):
                fps = 15.0
            self.reset(fps=fps)
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                lm = pose_service.detect_bgr(frame)
                self.process_landmarks(lm, frame_idx, frame_idx / fps)
                frame_idx += 1
        finally:
            cap.release()
        if frame_idx == 0:
            raise ValueError("Video file contains zero readable frames.")
        return self.finalize_session()
