"""Rule-based geometric Jumping Jacks analyzer (`ExerciseAnalyzer`).

NOT clinically validated and NOT ML-trained. Does not reuse squat ML models.
Tracks wrist Y position relative to nose/head and normalized ankle spread
(shoulder-width ratio) with two-threshold hysteresis:
- OPEN: both hands above nose/head AND feet spread wide
- CLOSED: both arms lowered AND feet together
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
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    compute_angle_3d,
)

EXERCISE_DISCLAIMER = (
    "Geometric rule-based analyzer — not clinically validated or ML-trained."
)

STATE_CLOSED = "CLOSED"
STATE_OPEN = "OPEN"


@register_analyzer
class JumpingJackAnalyzer(ExerciseAnalyzer):
    """Rule-based geometric Jumping Jack repetition counter & form verifier."""

    exercise_key = "jumping_jacks"
    display_name = "Jumping Jacks (Rule-Based)"
    supported_modes = ["webcam", "upload"]
    uses_sequence_pipeline = False

    def __init__(
        self,
        *,
        wide_spread_ratio: float = 1.35,
        closed_spread_ratio: float = 0.95,
        hands_up_margin: float = 0.0,
        hands_down_torso_frac: float = 0.35,
        smoothing_alpha: float = 0.65,
        min_rep_duration: float = 0.35,
        min_visibility: float = 0.45,
    ) -> None:
        self.wide_spread_ratio = wide_spread_ratio
        self.closed_spread_ratio = closed_spread_ratio
        self.hands_up_margin = hands_up_margin
        self.hands_down_torso_frac = hands_down_torso_frac
        self.smoothing_alpha = smoothing_alpha
        self.min_rep_duration = min_rep_duration
        self.min_visibility = min_visibility
        self.reset(fps=15.0)

    def reset(self, fps: float = 15.0) -> None:
        self.fps = float(fps) if fps and fps > 0 else 15.0
        self.state = STATE_CLOSED
        self.rep_count = 0
        self.smoothed_spread: Optional[float] = None
        self.rep_start_frame = 0
        self.rep_start_ts = 0.0
        self.peak_frame = 0
        self.peak_spread_ratio = 0.0
        self.peak_abduction_angle = 0.0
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
                cues=["Step back so full body from head to ankles is visible."],
                metrics={"landmarks_detected": False, "disclaimer": EXERCISE_DISCLAIMER},
            )

        req_indices = (
            NOSE,
            LEFT_SHOULDER,
            RIGHT_SHOULDER,
            LEFT_WRIST,
            RIGHT_WRIST,
            LEFT_HIP,
            RIGHT_HIP,
            LEFT_ANKLE,
            RIGHT_ANKLE,
        )
        avg_vis = sum(float(landmarks[i, 3]) for i in req_indices) / len(req_indices)
        if avg_vis < self.min_visibility:
            return FrameAnalysis(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                phase=self.state,
                rep_count=self.rep_count,
                cues=["Full body partially occluded — adjust front camera distance."],
                metrics={"landmarks_detected": True, "visibility_ok": False, "disclaimer": EXERCISE_DISCLAIMER},
            )

        self.frames_detected += 1

        nose_y = float(landmarks[NOSE, 1])
        l_sh_y = float(landmarks[LEFT_SHOULDER, 1])
        r_sh_y = float(landmarks[RIGHT_SHOULDER, 1])
        mid_sh_y = 0.5 * (l_sh_y + r_sh_y)
        mid_hip_y = 0.5 * (float(landmarks[LEFT_HIP, 1]) + float(landmarks[RIGHT_HIP, 1]))
        torso_len = max(abs(mid_hip_y - mid_sh_y), 0.10)

        l_wr_y = float(landmarks[LEFT_WRIST, 1])
        r_wr_y = float(landmarks[RIGHT_WRIST, 1])

        # Image coords: smaller Y means higher on screen
        hands_up = l_wr_y < (nose_y + self.hands_up_margin) and r_wr_y < (nose_y + self.hands_up_margin)
        hands_down_line = mid_sh_y + self.hands_down_torso_frac * torso_len
        hands_down = l_wr_y > hands_down_line and r_wr_y > hands_down_line

        shoulder_width = max(abs(float(landmarks[LEFT_SHOULDER, 0] - landmarks[RIGHT_SHOULDER, 0])), 0.08)
        ankle_spread = abs(float(landmarks[LEFT_ANKLE, 0] - landmarks[RIGHT_ANKLE, 0]))
        raw_spread_ratio = ankle_spread / shoulder_width

        if self.smoothed_spread is None:
            self.smoothed_spread = raw_spread_ratio
        else:
            self.smoothed_spread = (
                self.smoothing_alpha * raw_spread_ratio
                + (1.0 - self.smoothing_alpha) * self.smoothed_spread
            )
        spread_ratio = round(self.smoothed_spread, 2)
        feet_wide = spread_ratio >= self.wide_spread_ratio
        feet_together = spread_ratio <= self.closed_spread_ratio

        # Arm abduction angle (hip -> shoulder -> wrist) averaged across both arms
        l_abd = compute_angle_3d(
            landmarks[LEFT_HIP, :3], landmarks[LEFT_SHOULDER, :3], landmarks[LEFT_WRIST, :3]
        )
        r_abd = compute_angle_3d(
            landmarks[RIGHT_HIP, :3], landmarks[RIGHT_SHOULDER, :3], landmarks[RIGHT_WRIST, :3]
        )
        abduction_deg = round(0.5 * (l_abd + r_abd), 1)

        cues: List[str] = []
        completed_rep: Optional[RepResult] = None

        if self.state == STATE_CLOSED:
            if hands_up and feet_wide:
                self.state = STATE_OPEN
                self.rep_start_frame = frame_index
                self.rep_start_ts = timestamp_s
                self.peak_frame = frame_index
                self.peak_spread_ratio = spread_ratio
                self.peak_abduction_angle = abduction_deg
                self.current_warnings = []
                cues.append("Open position — jump back to closed")
            elif hands_up and not feet_wide:
                msg = "Jump feet wider apart"
                cues.append(msg)
                if msg not in self.current_warnings:
                    self.current_warnings.append(msg)
            elif feet_wide and not hands_up:
                msg = "Raise both hands above your head"
                cues.append(msg)
                if msg not in self.current_warnings:
                    self.current_warnings.append(msg)
            else:
                cues.append("Ready — jump out with hands overhead")

        elif self.state == STATE_OPEN:
            if spread_ratio >= self.peak_spread_ratio:
                self.peak_spread_ratio = spread_ratio
                self.peak_frame = frame_index
            self.peak_abduction_angle = max(self.peak_abduction_angle, abduction_deg)

            if hands_down and feet_together:
                dur = max(timestamp_s - self.rep_start_ts, 0.0)
                if dur >= self.min_rep_duration:
                    self.rep_count += 1
                    depth_q = "Full Jack" if not self.current_warnings else "Partial"
                    completed_rep = RepResult(
                        rep_number=self.rep_count,
                        exercise_name=self.exercise_key,
                        start_frame=self.rep_start_frame,
                        inflection_frame=self.peak_frame,
                        end_frame=frame_index,
                        duration_seconds=round(dur, 3),
                        min_primary_angle=round(self.peak_abduction_angle, 1),
                        depth_quality=depth_q,
                        warnings=list(self.current_warnings),
                        ml_result={
                            "status": "unavailable",
                            "model_key": "geometric_rule_verifier",
                            "model_version": "jumping_jacks_geom_v1",
                            "prob_good": None,
                            "label": None,
                            "confidence_flag": None,
                            "reason": "Rule-based geometric analyzer (not ML-trained).",
                            "disclaimer": EXERCISE_DISCLAIMER,
                        },
                        extra={
                            "peak_spread_ratio": round(self.peak_spread_ratio, 2),
                            "peak_abduction_angle": round(self.peak_abduction_angle, 1),
                            "min_body_line_angle": round(self.peak_spread_ratio, 2),
                        },
                    )
                    self.completed_reps.append(completed_rep)
                    cues.append(f"Jumping jack {self.rep_count} complete")
                self.state = STATE_CLOSED
                self.current_warnings = []
            elif hands_down and not feet_together:
                cues.append("Bring feet back together")
            elif feet_together and not hands_down:
                cues.append("Lower arms to sides")

        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            phase=self.state,
            rep_count=self.rep_count,
            primary_angle_deg=abduction_deg,
            cues=cues,
            metrics={
                "landmarks_detected": True,
                "visibility_ok": True,
                "ankle_spread_ratio": spread_ratio,
                "abduction_angle": abduction_deg,
                "hands_up": hands_up,
                "hands_down": hands_down,
                "feet_wide": feet_wide,
                "feet_together": feet_together,
                "disclaimer": EXERCISE_DISCLAIMER,
            },
            completed_rep=completed_rep,
        )

    def finalize_session(self) -> SessionSummary:
        duration = max(self.last_ts - (self.first_ts or 0.0), 0.0)
        valid_reps = sum(1 for r in self.completed_reps if r.depth_quality == "Full Jack")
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
