"""Phase 9: Rule-based geometric Push-ups analyzer (`ExerciseAnalyzer`).

NOT clinically validated and NOT ML-trained. Does not reuse squat ML models.
Tracks elbow 3D flexion angle, shoulder-hip-ankle body-line alignment (sag/pike
detection), depth quality, and hysteresis-smoothed FSM rep counts.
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
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    compute_angle_3d,
)
from backend.analyzers.surya_namaskar import LEFT_ELBOW, LEFT_WRIST, RIGHT_ELBOW, RIGHT_WRIST

EXERCISE_DISCLAIMER = (
    "Geometric rule-based analyzer — not clinically validated or ML-trained."
)

STATE_UP = "PLANK_UP"
STATE_DESCENDING = "DESCENDING"
STATE_BOTTOM = "BOTTOM"
STATE_ASCENDING = "ASCENDING"


def _signed_hip_deviation(sh: np.ndarray, hip: np.ndarray, ankle: np.ndarray) -> float:
    """Signed vertical deviation of hip relative to shoulder->ankle line (norm by body len).

    In MediaPipe image coords (y increases downward):
    - positive => hip DROPPED below line (hip sag!)
    - negative => hip RAISED above line (hip pike!)
    """
    dx = float(ankle[0] - sh[0])
    if abs(dx) < EPSILON:
        return 0.0
    t = max(0.0, min(1.0, float((hip[0] - sh[0]) / dx)))
    line_y = float(sh[1] + t * (ankle[1] - sh[1]))
    body_len = max(float(np.linalg.norm(ankle[:2] - sh[:2])), 0.05)
    return float((hip[1] - line_y) / body_len)


@register_analyzer
class PushupAnalyzer(ExerciseAnalyzer):
    """Rule-based geometric 3D Push-up repetition counter & body-line verifier."""

    exercise_key = "pushups"
    display_name = "Push-ups (Rule-Based)"
    supported_modes = ["webcam", "upload"]
    uses_sequence_pipeline = False

    def __init__(
        self,
        *,
        up_angle: float = 160.0,
        descent_angle: float = 140.0,
        target_depth_angle: float = 90.0,
        partial_depth_angle: float = 115.0,
        min_body_line_angle: float = 152.0,
        hip_dev_threshold: float = 0.08,
        smoothing_alpha: float = 0.60,
        min_rep_duration: float = 0.50,
        min_rom: float = 25.0,
        min_visibility: float = 0.45,
    ) -> None:
        self.up_angle = up_angle
        self.descent_angle = descent_angle
        self.target_depth_angle = target_depth_angle
        self.partial_depth_angle = partial_depth_angle
        self.min_body_line_angle = min_body_line_angle
        self.hip_dev_threshold = hip_dev_threshold
        self.smoothing_alpha = smoothing_alpha
        self.min_rep_duration = min_rep_duration
        self.min_rom = min_rom
        self.min_visibility = min_visibility
        self.reset(fps=15.0)

    def reset(self, fps: float = 15.0) -> None:
        self.fps = float(fps) if fps and fps > 0 else 15.0
        self.state = STATE_UP
        self.rep_count = 0
        self.smoothed_elbow: Optional[float] = None
        self.min_elbow_in_rep = 180.0
        self.min_body_line_in_rep = 180.0
        self.rep_start_frame = 0
        self.rep_start_ts = 0.0
        self.inflection_frame = 0
        self.active_side = "Left"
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
                cues=["Position camera sideways so full body is visible."],
                metrics={"landmarks_detected": False, "disclaimer": EXERCISE_DISCLAIMER},
            )

        core_vis = [
            float(landmarks[i, 3])
            for i in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_HIP, RIGHT_HIP, LEFT_ANKLE, RIGHT_ANKLE)
        ]
        if sum(core_vis) / len(core_vis) < self.min_visibility:
            return FrameAnalysis(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                phase=self.state,
                rep_count=self.rep_count,
                cues=["Body partially occluded — adjust side camera angle."],
                metrics={"landmarks_detected": True, "visibility_ok": False, "disclaimer": EXERCISE_DISCLAIMER},
            )

        self.frames_detected += 1

        # Lock lateral tracking side during active rep to prevent mid-rep angle spikes
        l_vis = float(landmarks[LEFT_SHOULDER, 3] + landmarks[LEFT_ELBOW, 3] + landmarks[LEFT_WRIST, 3])
        r_vis = float(landmarks[RIGHT_SHOULDER, 3] + landmarks[RIGHT_ELBOW, 3] + landmarks[RIGHT_WRIST, 3])
        if self.state == STATE_UP and abs(l_vis - r_vis) > 0.15:
            self.active_side = "Left" if l_vis > r_vis else "Right"
        side = self.active_side
        if side == "Left":
            sh, el, wr, hip, ank = (
                landmarks[LEFT_SHOULDER, :3],
                landmarks[LEFT_ELBOW, :3],
                landmarks[LEFT_WRIST, :3],
                landmarks[LEFT_HIP, :3],
                landmarks[LEFT_ANKLE, :3],
            )
        else:
            sh, el, wr, hip, ank = (
                landmarks[RIGHT_SHOULDER, :3],
                landmarks[RIGHT_ELBOW, :3],
                landmarks[RIGHT_WRIST, :3],
                landmarks[RIGHT_HIP, :3],
                landmarks[RIGHT_ANKLE, :3],
            )

        raw_elbow = compute_angle_3d(sh, el, wr)
        if self.smoothed_elbow is None:
            self.smoothed_elbow = raw_elbow
        else:
            self.smoothed_elbow = (
                self.smoothing_alpha * raw_elbow + (1.0 - self.smoothing_alpha) * self.smoothed_elbow
            )
        elbow = round(self.smoothed_elbow, 1)
        body_line = round(compute_angle_3d(sh, hip, ank), 1)
        front_view_warning = abs(float(ank[0] - sh[0])) < 0.08
        hip_dev = 0.0 if front_view_warning else _signed_hip_deviation(sh, hip, ank)

        cues: List[str] = []
        completed_rep: Optional[RepResult] = None

        # Continuous sag/pike posture check (or warn if facing camera head-on)
        alignment_status = "aligned"
        if front_view_warning:
            alignment_status = "poor_camera_angle"
            msg = "Turn sideways to the camera for accurate body-line tracking"
            cues.append(msg)
            if self.state != STATE_UP and msg not in self.current_warnings:
                self.current_warnings.append(msg)
        elif body_line < self.min_body_line_angle or abs(hip_dev) > self.hip_dev_threshold:
            if hip_dev > self.hip_dev_threshold:
                alignment_status = "hip_sag"
                msg = "Engage core — hips sagging"
            elif hip_dev < -self.hip_dev_threshold:
                alignment_status = "hip_pike"
                msg = "Lower hips into a straight line"
            else:
                alignment_status = "misaligned"
                msg = "Keep head-to-heel body line straight"
            cues.append(msg)
            if self.state != STATE_UP and msg not in self.current_warnings:
                self.current_warnings.append(msg)

        if self.state != STATE_UP:
            self.min_body_line_in_rep = min(self.min_body_line_in_rep, body_line)

        # Hysteresis FSM
        if self.state == STATE_UP:
            if elbow < self.descent_angle:
                self.state = STATE_DESCENDING
                self.rep_start_frame = frame_index
                self.rep_start_ts = timestamp_s
                self.inflection_frame = frame_index
                self.min_elbow_in_rep = elbow
                self.min_body_line_in_rep = body_line
                self.current_warnings = list(cues)
                if not cues:
                    cues.append("Lower chest with control")
            elif not cues:
                cues.append("Ready — maintain plank line")

        elif self.state == STATE_DESCENDING:
            if elbow <= self.min_elbow_in_rep:
                self.min_elbow_in_rep = elbow
                self.inflection_frame = frame_index
            elif elbow > self.min_elbow_in_rep + 5.0:
                self.state = STATE_BOTTOM if elbow <= self.partial_depth_angle else STATE_ASCENDING

        elif self.state == STATE_BOTTOM:
            if elbow <= self.min_elbow_in_rep:
                self.min_elbow_in_rep = elbow
                self.inflection_frame = frame_index
            elif elbow > self.min_elbow_in_rep + 6.0:
                self.state = STATE_ASCENDING
                cues.append("Press back up steadily")

        elif self.state == STATE_ASCENDING:
            if elbow <= self.min_elbow_in_rep:
                self.min_elbow_in_rep = elbow
                self.inflection_frame = frame_index
            if elbow >= self.up_angle:
                dur = max(timestamp_s - self.rep_start_ts, 0.0)
                rom = self.up_angle - self.min_elbow_in_rep
                if dur >= self.min_rep_duration and rom >= self.min_rom:
                    self.rep_count += 1
                    if self.min_elbow_in_rep <= self.target_depth_angle:
                        depth_q = "Full Depth"
                    elif self.min_elbow_in_rep <= self.partial_depth_angle:
                        depth_q = "Partial"
                    else:
                        depth_q = "Shallow"
                        self.current_warnings.append("Lower chest closer to the floor")

                    completed_rep = RepResult(
                        rep_number=self.rep_count,
                        exercise_name=self.exercise_key,
                        start_frame=self.rep_start_frame,
                        inflection_frame=self.inflection_frame,
                        end_frame=frame_index,
                        duration_seconds=round(dur, 3),
                        min_primary_angle=round(self.min_elbow_in_rep, 1),
                        depth_quality=depth_q,
                        warnings=list(self.current_warnings),
                        ml_result={
                            "status": "unavailable",
                            "model_key": "geometric_rule_verifier",
                            "model_version": "pushups_geom_v1",
                            "prob_good": None,
                            "label": None,
                            "confidence_flag": None,
                            "reason": "Rule-based geometric analyzer (not ML-trained).",
                            "disclaimer": EXERCISE_DISCLAIMER,
                        },
                        extra={
                            "min_elbow_angle": round(self.min_elbow_in_rep, 1),
                            "min_body_line_angle": round(self.min_body_line_in_rep, 1),
                            "active_side": side,
                        },
                    )
                    self.completed_reps.append(completed_rep)
                    cues.append(f"Push-up {self.rep_count} complete ({depth_q})")
                self.state = STATE_UP
                self.current_warnings = []

        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            phase=self.state,
            rep_count=self.rep_count,
            primary_angle_deg=elbow,
            cues=cues,
            metrics={
                "landmarks_detected": True,
                "visibility_ok": True,
                "elbow_angle": elbow,
                "body_line_angle": body_line,
                "hip_deviation": round(hip_dev, 3),
                "alignment_status": alignment_status,
                "active_side": side,
                "disclaimer": EXERCISE_DISCLAIMER,
            },
            completed_rep=completed_rep,
        )

    def finalize_session(self) -> SessionSummary:
        duration = max(self.last_ts - (self.first_ts or 0.0), 0.0)
        valid_reps = sum(
            1 for r in self.completed_reps if r.depth_quality == "Full Depth"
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
