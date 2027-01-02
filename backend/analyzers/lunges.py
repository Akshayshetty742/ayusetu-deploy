"""Phase 9: Rule-based geometric Lunges analyzer (`ExerciseAnalyzer`).

NOT clinically validated and NOT ML-trained. Does not reuse squat ML models.
Tracks front/back knee 3D angles, torso uprightness, depth quality, and
split-stance symmetry using a hysteresis-smoothed FSM.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional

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

EXERCISE_DISCLAIMER = (
    "Geometric rule-based analyzer — not clinically validated or ML-trained."
)

STATE_STAND = "STANDING"
STATE_DESCENDING = "DESCENDING"
STATE_BOTTOM = "BOTTOM"
STATE_ASCENDING = "ASCENDING"


@register_analyzer
class LungeAnalyzer(ExerciseAnalyzer):
    """Rule-based geometric 3D Lunge repetition counter & alignment verifier."""

    exercise_key = "lunges"
    display_name = "Lunges (Rule-Based)"
    supported_modes = ["webcam", "upload"]
    uses_sequence_pipeline = False

    def __init__(
        self,
        *,
        stand_angle: float = 160.0,
        descent_angle: float = 140.0,
        target_depth_angle: float = 100.0,  # Calibrated on UI-PRMD m03 Kinect Euler-X (BalAcc peak 61.0%)
        deep_depth_angle: float = 85.0,
        max_torso_lean: float = 18.0,       # Calibrated on UI-PRMD m03 3D FK torso lean (OPT max 13.6°, AUC 0.861)
        smoothing_alpha: float = 0.60,
        min_rep_duration: float = 0.60,
        min_rom: float = 25.0,
        min_visibility: float = 0.45,
    ) -> None:
        self.stand_angle = stand_angle
        self.descent_angle = descent_angle
        self.target_depth_angle = target_depth_angle
        self.deep_depth_angle = deep_depth_angle
        self.max_torso_lean = max_torso_lean
        self.smoothing_alpha = smoothing_alpha
        self.min_rep_duration = min_rep_duration
        self.min_rom = min_rom
        self.min_visibility = min_visibility
        self.reset(fps=15.0)

    def reset(self, fps: float = 15.0) -> None:
        self.fps = float(fps) if fps and fps > 0 else 15.0
        self.state = STATE_STAND
        self.rep_count = 0
        self.smoothed_front_knee: Optional[float] = None
        self.min_front_knee = 180.0
        self.min_back_knee = 180.0
        self.max_torso_lean_in_rep = 0.0
        self.max_knee_spread_in_rep = 0.0
        self.rep_start_frame = 0
        self.rep_start_ts = 0.0
        self.inflection_frame = 0
        self.front_side_in_rep = "Left"
        self.current_warnings: List[str] = []
        self.completed_reps: List[RepResult] = []
        self.first_ts: Optional[float] = None
        self.last_ts = 0.0
        self.frames_seen = 0
        self.frames_detected = 0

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
            return FrameAnalysis(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                phase=self.state,
                rep_count=self.rep_count,
                cues=["Step back so full body is visible."],
                metrics={"landmarks_detected": False, "disclaimer": EXERCISE_DISCLAIMER},
            )

        lb_vis = [float(landmarks[i, 3]) for i in (LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE)]
        if sum(lb_vis) / len(lb_vis) < self.min_visibility:
            return FrameAnalysis(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                phase=self.state,
                rep_count=self.rep_count,
                cues=["Lower-body landmarks occluded — adjust camera framing."],
                metrics={"landmarks_detected": True, "visibility_ok": False, "disclaimer": EXERCISE_DISCLAIMER},
            )

        self.frames_detected += 1

        lk = compute_angle_3d(
            landmarks[LEFT_HIP, :3], landmarks[LEFT_KNEE, :3], landmarks[LEFT_ANKLE, :3]
        )
        rk = compute_angle_3d(
            landmarks[RIGHT_HIP, :3], landmarks[RIGHT_KNEE, :3], landmarks[RIGHT_ANKLE, :3]
        )
        # Lock lead leg once rep starts to prevent mid-rep side-flipping jitter
        if self.state != STATE_STAND:
            front_side = self.front_side_in_rep
            raw_front, back_knee = (lk, rk) if front_side == "Left" else (rk, lk)
        else:
            # Side-selection hysteresis when standing
            if abs(lk - rk) <= 6.0:
                front_side = self.front_side_in_rep
                raw_front, back_knee = (lk, rk) if front_side == "Left" else (rk, lk)
            elif lk < rk:
                raw_front, back_knee, front_side = lk, rk, "Left"
            else:
                raw_front, back_knee, front_side = rk, lk, "Right"

        if self.smoothed_front_knee is None:
            self.smoothed_front_knee = raw_front
        else:
            self.smoothed_front_knee = (
                self.smoothing_alpha * raw_front + (1.0 - self.smoothing_alpha) * self.smoothed_front_knee
            )
        front_knee = round(self.smoothed_front_knee, 1)

        # Torso uprightness vs upward vertical [0, -1]
        mid_sh = 0.5 * (landmarks[LEFT_SHOULDER, :2] + landmarks[RIGHT_SHOULDER, :2])
        mid_hi = 0.5 * (landmarks[LEFT_HIP, :2] + landmarks[RIGHT_HIP, :2])
        dx = float(mid_sh[0] - mid_hi[0])
        dy = float(mid_sh[1] - mid_hi[1])
        tv_norm = math.hypot(dx, dy)
        torso_lean = (
            round(math.degrees(math.acos(max(-1.0, min(1.0, -dy / tv_norm)))), 1)
            if tv_norm > EPSILON
            else 0.0
        )

        # Normalized ankle spread (to flag bilateral squat vs split lunge)
        torso_len = max(tv_norm, 0.05)
        ankle_spread = float(abs(landmarks[LEFT_ANKLE, 0] - landmarks[RIGHT_ANKLE, 0]) / torso_len)

        cues: List[str] = []
        completed_rep: Optional[RepResult] = None

        if self.state != STATE_STAND:
            self.max_torso_lean_in_rep = max(self.max_torso_lean_in_rep, torso_lean)
            self.min_back_knee = min(self.min_back_knee, back_knee)
            self.max_knee_spread_in_rep = max(self.max_knee_spread_in_rep, ankle_spread)
            if torso_lean > self.max_torso_lean:
                msg = "Keep torso upright"
                if msg not in self.current_warnings:
                    self.current_warnings.append(msg)
                cues.append(msg)

        # Hysteresis FSM
        if self.state == STATE_STAND:
            if front_knee < self.descent_angle:
                self.state = STATE_DESCENDING
                self.rep_start_frame = frame_index
                self.rep_start_ts = timestamp_s
                self.inflection_frame = frame_index
                self.min_front_knee = front_knee
                self.min_back_knee = back_knee
                self.max_torso_lean_in_rep = torso_lean
                self.max_knee_spread_in_rep = ankle_spread
                self.front_side_in_rep = front_side
                self.current_warnings = []
                cues.append("Lower into lunge under control")
            else:
                cues.append("Ready — step into a controlled lunge")

        elif self.state == STATE_DESCENDING:
            if front_knee <= self.min_front_knee:
                self.min_front_knee = front_knee
                self.inflection_frame = frame_index
            elif front_knee > self.min_front_knee + 5.0:
                self.state = STATE_BOTTOM if front_knee <= self.target_depth_angle + 8.0 else STATE_ASCENDING

        elif self.state == STATE_BOTTOM:
            if front_knee <= self.min_front_knee:
                self.min_front_knee = front_knee
                self.inflection_frame = frame_index
            elif front_knee > self.min_front_knee + 6.0:
                self.state = STATE_ASCENDING
                cues.append("Drive up through the front heel")

        elif self.state == STATE_ASCENDING:
            if front_knee <= self.min_front_knee:
                self.min_front_knee = front_knee
                self.inflection_frame = frame_index
            if front_knee >= self.stand_angle:
                dur = max(timestamp_s - self.rep_start_ts, 0.0)
                rom = self.stand_angle - self.min_front_knee
                if dur >= self.min_rep_duration and rom >= self.min_rom:
                    self.rep_count += 1
                    if self.min_front_knee <= self.deep_depth_angle:
                        depth_q = "Deep"
                    elif self.min_front_knee <= self.target_depth_angle:
                        depth_q = "Target Depth"
                    else:
                        depth_q = "Shallow"
                        self.current_warnings.append("Lower front knee toward 90°")

                    # Flag bilateral squats (feet close together horizontally) instead of true split lunges
                    if self.max_knee_spread_in_rep < 0.35:
                        spread_warn = "Stance too narrow — step into a split lunge (looks bilateral)"
                        if spread_warn not in self.current_warnings:
                            self.current_warnings.append(spread_warn)

                    completed_rep = RepResult(
                        rep_number=self.rep_count,
                        exercise_name=self.exercise_key,
                        start_frame=self.rep_start_frame,
                        inflection_frame=self.inflection_frame,
                        end_frame=frame_index,
                        duration_seconds=round(dur, 3),
                        min_primary_angle=round(self.min_front_knee, 1),
                        depth_quality=depth_q,
                        warnings=list(self.current_warnings),
                        ml_result={
                            "status": "unavailable",
                            "model_key": "geometric_rule_verifier",
                            "model_version": "lunges_geom_v1",
                            "prob_good": None,
                            "label": None,
                            "confidence_flag": None,
                            "reason": "Rule-based geometric analyzer (not ML-trained).",
                            "disclaimer": EXERCISE_DISCLAIMER,
                        },
                        extra={
                            "front_knee_angle": round(self.min_front_knee, 1),
                            "back_knee_angle": round(self.min_back_knee, 1),
                            "max_torso_incline": round(self.max_torso_lean_in_rep, 1),
                            "front_side": self.front_side_in_rep,
                            "ankle_spread_ratio": round(self.max_knee_spread_in_rep, 2),
                        },
                    )
                    self.completed_reps.append(completed_rep)
                    cues.append(f"Lunge {self.rep_count} complete ({depth_q})")
                self.state = STATE_STAND
                self.current_warnings = []

        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            phase=self.state,
            rep_count=self.rep_count,
            primary_angle_deg=front_knee,
            cues=cues,
            metrics={
                "landmarks_detected": True,
                "visibility_ok": True,
                "front_knee_angle": front_knee,
                "back_knee_angle": round(back_knee, 1),
                "front_side": front_side,
                "torso_lean": torso_lean,
                "ankle_spread_ratio": round(ankle_spread, 2),
                "disclaimer": EXERCISE_DISCLAIMER,
            },
            completed_rep=completed_rep,
        )

    def finalize_session(self) -> SessionSummary:
        duration = max(self.last_ts - (self.first_ts or 0.0), 0.0)
        valid_reps = sum(
            1 for r in self.completed_reps if r.depth_quality in {"Deep", "Target Depth"}
        )
        effective_fps = (
            self.frames_seen / duration if duration > 0.5 and self.frames_seen > 1 else self.fps
        )
        return SessionSummary(
            exercise_name=self.exercise_key,
            total_reps=len(self.completed_reps),
            valid_reps=valid_reps,
            duration_seconds=round(duration, 2),
            capture_fps=round(effective_fps, 2),
            reps=list(self.completed_reps),
            metadata={
                "verifier_type": "geometric_rule_based_not_ml",
                "frames_seen": self.frames_seen,
                "frames_detected": self.frames_detected,
                "disclaimer": EXERCISE_DISCLAIMER,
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
