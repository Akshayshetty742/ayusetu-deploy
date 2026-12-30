"""SquatAnalyzer combining real-time FSM cues + Phase 6.5 clean-v2 ML scoring."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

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
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
)
from backend.analyzers.rep_features import RepFeatureBuffer
from backend.config import (
    FPS_MISMATCH_TOLERANCE,
    MODEL_VERSION,
    PRIMARY_MODEL_KEY,
    RESEARCH_DISCLAIMER,
    TRAINING_FPS,
)
from backend.services.ml_inference import SquatQualityInferenceService

STATE_STAND = "STANDING"
STATE_DESCENDING = "DESCENDING"
STATE_BOTTOM = "BOTTOM_INFLECTION"
STATE_ASCENDING = "ASCENDING"


def _angle_2d(p_a: Tuple[float, float], p_b: Tuple[float, float], p_c: Tuple[float, float]) -> float:
    v1x, v1y = p_a[0] - p_b[0], p_a[1] - p_b[1]
    v2x, v2y = p_c[0] - p_b[0], p_c[1] - p_b[1]
    m1 = math.hypot(v1x, v1y)
    m2 = math.hypot(v2x, v2y)
    if m1 < 1e-6 or m2 < 1e-6:
        return 180.0
    cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (m1 * m2)))
    return round(math.degrees(math.acos(cos_t)), 1)


def _torso_incline_2d(sh: Tuple[float, float], hip: Tuple[float, float]) -> float:
    dx = abs(sh[0] - hip[0])
    dy = abs(sh[1] - hip[1])
    if dy < 1e-6:
        return 90.0
    return round(math.degrees(math.atan2(dx, dy)), 1)


def _valgus_ratio_2d(lk: Tuple[float, float], rk: Tuple[float, float], la: Tuple[float, float], ra: Tuple[float, float]) -> float:
    ankle_d = math.hypot(la[0] - ra[0], la[1] - ra[1])
    if ankle_d < 0.05:
        return 1.0
    knee_d = math.hypot(lk[0] - rk[0], lk[1] - rk[1])
    return round(knee_d / ankle_d, 3)


@register_analyzer
class SquatAnalyzer(ExerciseAnalyzer):
    """Dual FSM + Phase 6.5 ML squat analyzer (front-view optimized)."""

    exercise_key = "squat"
    display_name = "Bodyweight Squat (Front-View)"
    supported_modes = ["webcam", "upload"]
    uses_sequence_pipeline = False

    def __init__(
        self,
        ml_service: Optional[SquatQualityInferenceService] = None,
        *,
        model_key: str = PRIMARY_MODEL_KEY,
        stand_angle: float = 160.0,
        descent_angle: float = 145.0,
        valid_depth_angle: float = 100.0,
        deep_depth_angle: float = 80.0,
        max_torso_lean: float = 38.0,
        min_valgus_ratio: float = 0.85,
        smoothing_alpha: float = 0.65,
        min_rep_duration: float = 0.6,
        min_descent_rom: float = 20.0,
        min_lower_body_visibility: float = 0.45,
    ) -> None:
        self.ml_service = ml_service
        self.model_key = model_key
        self.stand_angle = stand_angle
        self.descent_angle = descent_angle
        self.valid_depth_angle = valid_depth_angle
        self.deep_depth_angle = deep_depth_angle
        self.max_torso_lean = max_torso_lean
        self.min_valgus_ratio = min_valgus_ratio
        self.smoothing_alpha = smoothing_alpha
        self.min_rep_duration = min_rep_duration
        self.min_descent_rom = min_descent_rom
        self.min_lower_body_visibility = min_lower_body_visibility
        self.reset(fps=TRAINING_FPS)

    def reset(self, fps: float = TRAINING_FPS) -> None:
        self.fps = float(fps) if fps and fps > 0 else TRAINING_FPS
        self.state = STATE_STAND
        self.rep_count = 0
        self.smoothed_knee: Optional[float] = None
        self.min_angle_in_rep = 180.0
        self.max_torso_in_rep = 0.0
        self.min_valgus_in_rep = 1.0
        self.rep_start_frame = 0
        self.rep_start_ts = 0.0
        self.inflection_frame = 0
        self.current_warnings: List[str] = []
        self.first_ts: Optional[float] = None
        self.last_ts: float = 0.0
        self.completed_reps: List[RepResult] = []
        self.buffer = RepFeatureBuffer(fps=self.fps)
        self.rep_in_progress = False
        self.frames_seen = 0
        self.frames_detected = 0

    def _select_active_side(self, lm: np.ndarray) -> str:
        l_vis = float(lm[LEFT_HIP, 3] + lm[LEFT_KNEE, 3] + lm[LEFT_ANKLE, 3])
        r_vis = float(lm[RIGHT_HIP, 3] + lm[RIGHT_KNEE, 3] + lm[RIGHT_ANKLE, 3])
        return "Left" if l_vis >= r_vis else "Right"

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

        if landmarks is None or landmarks.shape != (33, 5):
            if self.rep_in_progress:
                self.buffer.push_frame(None, frame_index)
            return FrameAnalysis(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                phase=self.state,
                rep_count=self.rep_count,
                cues=["Step back so full body is visible facing camera"],
                metrics={"landmarks_detected": False},
            )

        # Visibility guard: prevent hallucinated FSM reps when lower body is out of frame
        lb_vis = [
            float(landmarks[i, 3])
            for i in (LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE)
        ]
        mean_lb_vis = sum(lb_vis) / len(lb_vis)
        if mean_lb_vis < self.min_lower_body_visibility:
            if self.rep_in_progress:
                self.buffer.push_frame(landmarks, frame_index)
            return FrameAnalysis(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                phase=self.state,
                rep_count=self.rep_count,
                cues=["Lower body out of frame — step back"],
                metrics={
                    "landmarks_detected": True,
                    "visibility_ok": False,
                    "lower_body_visibility": round(mean_lb_vis, 3),
                },
            )

        self.frames_detected += 1
        side = self._select_active_side(landmarks)
        if side == "Left":
            sh, hip, knee, ankle = (
                (float(landmarks[LEFT_SHOULDER, 0]), float(landmarks[LEFT_SHOULDER, 1])),
                (float(landmarks[LEFT_HIP, 0]), float(landmarks[LEFT_HIP, 1])),
                (float(landmarks[LEFT_KNEE, 0]), float(landmarks[LEFT_KNEE, 1])),
                (float(landmarks[LEFT_ANKLE, 0]), float(landmarks[LEFT_ANKLE, 1])),
            )
        else:
            sh, hip, knee, ankle = (
                (float(landmarks[RIGHT_SHOULDER, 0]), float(landmarks[RIGHT_SHOULDER, 1])),
                (float(landmarks[RIGHT_HIP, 0]), float(landmarks[RIGHT_HIP, 1])),
                (float(landmarks[RIGHT_KNEE, 0]), float(landmarks[RIGHT_KNEE, 1])),
                (float(landmarks[RIGHT_ANKLE, 0]), float(landmarks[RIGHT_ANKLE, 1])),
            )

        raw_knee = _angle_2d(hip, knee, ankle)
        if self.smoothed_knee is None:
            self.smoothed_knee = raw_knee
        else:
            self.smoothed_knee = round(
                self.smoothing_alpha * raw_knee + (1.0 - self.smoothing_alpha) * self.smoothed_knee,
                1,
            )
        knee_angle = self.smoothed_knee
        torso = _torso_incline_2d(sh, hip)
        valgus = _valgus_ratio_2d(
            (float(landmarks[LEFT_KNEE, 0]), float(landmarks[LEFT_KNEE, 1])),
            (float(landmarks[RIGHT_KNEE, 0]), float(landmarks[RIGHT_KNEE, 1])),
            (float(landmarks[LEFT_ANKLE, 0]), float(landmarks[LEFT_ANKLE, 1])),
            (float(landmarks[RIGHT_ANKLE, 0]), float(landmarks[RIGHT_ANKLE, 1])),
        )

        # Always keep bounded rolling calibration frames updated without mutating private lists
        if not self.rep_in_progress:
            self.buffer.push_calibration_frame(landmarks)
        else:
            self.buffer.push_frame(landmarks, frame_index)

        cues: List[str] = []
        completed_rep: Optional[RepResult] = None

        # Safety warnings during active rep
        if self.state != STATE_STAND:
            self.max_torso_in_rep = max(self.max_torso_in_rep, torso)
            self.min_valgus_in_rep = min(self.min_valgus_in_rep, valgus)
            if torso > self.max_torso_lean:
                msg = "Keep chest upright"
                if msg not in self.current_warnings:
                    self.current_warnings.append(msg)
                cues.append(msg)
            if valgus < self.min_valgus_ratio:
                msg = "Push knees outward"
                if msg not in self.current_warnings:
                    self.current_warnings.append(msg)
                cues.append(msg)

        # State transitions
        if self.state == STATE_STAND:
            if knee_angle < self.descent_angle:
                self.state = STATE_DESCENDING
                self.rep_in_progress = True
                self.rep_start_frame = frame_index
                self.rep_start_ts = timestamp_s
                self.inflection_frame = frame_index
                self.min_angle_in_rep = knee_angle
                self.max_torso_in_rep = torso
                self.min_valgus_in_rep = valgus
                self.current_warnings = []
                # Start clean rep window from this frame
                self.buffer.reset(fps=self.fps)
                self.buffer.push_frame(landmarks, frame_index)
                cues.append("Lower under control")
            else:
                cues.append("Ready — squat facing the camera")

        elif self.state == STATE_DESCENDING:
            if knee_angle <= self.min_angle_in_rep:
                self.min_angle_in_rep = knee_angle
                self.inflection_frame = frame_index
            elif knee_angle > self.min_angle_in_rep + 4.0:
                self.state = STATE_BOTTOM if knee_angle < self.valid_depth_angle else STATE_ASCENDING

        elif self.state == STATE_BOTTOM:
            if knee_angle <= self.min_angle_in_rep:
                self.min_angle_in_rep = knee_angle
                self.inflection_frame = frame_index
            elif knee_angle > self.min_angle_in_rep + 5.0:
                self.state = STATE_ASCENDING
                cues.append("Drive up steadily")

        elif self.state == STATE_ASCENDING:
            if knee_angle <= self.min_angle_in_rep:
                self.min_angle_in_rep = knee_angle
                self.inflection_frame = frame_index
            if knee_angle >= self.stand_angle:
                dur = max(timestamp_s - self.rep_start_ts, 0.0)
                rom = self.stand_angle - self.min_angle_in_rep
                if dur >= self.min_rep_duration and rom >= self.min_descent_rom:
                    self.rep_count += 1
                    if self.min_angle_in_rep <= self.deep_depth_angle:
                        depth_q = "Deep"
                    elif self.min_angle_in_rep <= self.valid_depth_angle:
                        depth_q = "Target / Parallel"
                    else:
                        depth_q = "Shallow"
                        self.current_warnings.append("Aim slightly deeper next rep")

                    # Use real elapsed duration for live FPS when timestamps span the rep
                    rep_frames = len(self.buffer._frames)
                    effective_rep_fps = (rep_frames / dur) if dur > 0.1 else self.fps
                    self.buffer.fps = float(effective_rep_fps)
                    extraction = self.buffer.extract_and_clear(
                        inflection_frame_index=self.inflection_frame,
                        enforce_gating=True,
                    )
                    if self.ml_service is not None:
                        ml_res = self.ml_service.predict_from_extraction(
                            extraction,
                            model_key=self.model_key,
                            actual_fps=effective_rep_fps,
                        ).to_dict()
                    else:
                        ml_res = {
                            "status": "unavailable",
                            "model_key": self.model_key,
                            "model_version": MODEL_VERSION,
                            "prob_good": None,
                            "label": None,
                            "confidence_flag": None,
                            "reason": "ML inference service not configured.",
                            "fps_mismatch_warning": abs(effective_rep_fps - TRAINING_FPS) > FPS_MISMATCH_TOLERANCE,
                            "disclaimer": RESEARCH_DISCLAIMER,
                        }

                    completed_rep = RepResult(
                        rep_number=self.rep_count,
                        exercise_name=self.exercise_key,
                        start_frame=self.rep_start_frame,
                        inflection_frame=self.inflection_frame,
                        end_frame=frame_index,
                        duration_seconds=round(dur, 3),
                        min_primary_angle=round(self.min_angle_in_rep, 1),
                        depth_quality=depth_q,
                        warnings=list(self.current_warnings),
                        features=extraction.features,
                        ml_result=ml_res,
                        extra={
                            "max_torso_incline": round(self.max_torso_in_rep, 1),
                            "min_valgus_ratio": round(self.min_valgus_in_rep, 3),
                            "active_side": side,
                        },
                    )
                    self.completed_reps.append(completed_rep)
                    cues.append(f"Rep {self.rep_count} complete ({depth_q})")
                else:
                    self.buffer.reset(fps=self.fps)

                self.state = STATE_STAND
                self.rep_in_progress = False
                self.current_warnings = []

        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            phase=self.state,
            rep_count=self.rep_count,
            primary_angle_deg=knee_angle,
            cues=cues,
            metrics={
                "landmarks_detected": True,
                "active_side": side,
                "knee_angle": knee_angle,
                "torso_incline": torso,
                "valgus_ratio": valgus,
            },
            completed_rep=completed_rep,
        )

    def finalize_session(self) -> SessionSummary:
        duration = max(self.last_ts - (self.first_ts or 0.0), 0.0)
        valid_fsm = sum(
            1 for r in self.completed_reps if r.depth_quality in {"Deep", "Target / Parallel"}
        )
        effective_fps = (
            self.frames_seen / duration if duration > 0.5 and self.frames_seen > 1 else self.fps
        )
        return SessionSummary(
            exercise_name=self.exercise_key,
            total_reps=len(self.completed_reps),
            valid_reps=valid_fsm,
            duration_seconds=round(duration, 2),
            capture_fps=round(effective_fps, 2),
            reps=list(self.completed_reps),
            metadata={
                "frames_seen": self.frames_seen,
                "frames_detected": self.frames_detected,
                "model_key": self.model_key,
                "model_version": MODEL_VERSION,
                "fps_mismatch_warning": abs(effective_fps - TRAINING_FPS) > FPS_MISMATCH_TOLERANCE,
                "training_fps": TRAINING_FPS,
                "disclaimer": RESEARCH_DISCLAIMER,
            },
        )

    def analyze_video_file(self, video_path: str, pose_service: Any) -> SessionSummary:
        """Process an entire uploaded video file frame-by-frame and return SessionSummary."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            raise ValueError("Unable to decode video file.")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.0 or not math.isfinite(fps):
                fps = TRAINING_FPS
            self.reset(fps=fps)

            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts = frame_idx / fps
                lm = pose_service.detect_bgr(frame)
                self.process_landmarks(lm, frame_idx, ts)
                frame_idx += 1
        finally:
            cap.release()

        if frame_idx == 0:
            raise ValueError("Video file contains zero readable frames.")
        return self.finalize_session()
