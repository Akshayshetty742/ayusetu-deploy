"""Rule-based geometric Bicep Curls analyzer (`ExerciseAnalyzer`).

NOT clinically validated and NOT ML-trained. Does not reuse squat ML models.
Tracks elbow 3D flexion angle (shoulder-elbow-wrist) with two-threshold
hysteresis and hip-shoulder-elbow drift check for elbow swing warnings.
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
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    compute_angle_3d,
)

EXERCISE_DISCLAIMER = (
    "Geometric rule-based analyzer — not clinically validated or ML-trained."
)

STATE_EXTENDED = "EXTENDED"
STATE_CURLING = "CURLING"
STATE_TOP = "TOP"
STATE_LOWERING = "LOWERING"


@register_analyzer
class BicepCurlAnalyzer(ExerciseAnalyzer):
    """Rule-based geometric 3D Bicep Curl repetition counter & swing verifier."""

    exercise_key = "bicep_curls"
    display_name = "Bicep Curls (Rule-Based)"
    supported_modes = ["webcam", "upload"]
    uses_sequence_pipeline = False

    def __init__(
        self,
        *,
        extended_angle: float = 150.0,
        start_curl_angle: float = 135.0,
        target_top_angle: float = 60.0,
        partial_top_angle: float = 85.0,
        max_elbow_drift_angle: float = 35.0,
        smoothing_alpha: float = 0.60,
        min_rep_duration: float = 0.45,
        min_rom: float = 35.0,
        min_visibility: float = 0.45,
    ) -> None:
        self.extended_angle = extended_angle
        self.start_curl_angle = start_curl_angle
        self.target_top_angle = target_top_angle
        self.partial_top_angle = partial_top_angle
        self.max_elbow_drift_angle = max_elbow_drift_angle
        self.smoothing_alpha = smoothing_alpha
        self.min_rep_duration = min_rep_duration
        self.min_rom = min_rom
        self.min_visibility = min_visibility
        self.reset(fps=15.0)

    def reset(self, fps: float = 15.0) -> None:
        self.fps = float(fps) if fps and fps > 0 else 15.0
        self.state = STATE_EXTENDED
        self.rep_count = 0
        self.smoothed_elbow: Optional[float] = None
        self.min_elbow_in_rep = 180.0
        self.max_drift_in_rep = 0.0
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
                cues=["Face the camera with arms and hips visible."],
                metrics={"landmarks_detected": False, "disclaimer": EXERCISE_DISCLAIMER},
            )

        l_arm_vis = (
            float(landmarks[LEFT_SHOULDER, 3])
            + float(landmarks[LEFT_ELBOW, 3])
            + float(landmarks[LEFT_WRIST, 3])
            + float(landmarks[LEFT_HIP, 3])
        ) / 4.0
        r_arm_vis = (
            float(landmarks[RIGHT_SHOULDER, 3])
            + float(landmarks[RIGHT_ELBOW, 3])
            + float(landmarks[RIGHT_WRIST, 3])
            + float(landmarks[RIGHT_HIP, 3])
        ) / 4.0
        if max(l_arm_vis, r_arm_vis) < self.min_visibility:
            return FrameAnalysis(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                phase=self.state,
                rep_count=self.rep_count,
                cues=["Arms partially occluded — step back for front view framing."],
                metrics={"landmarks_detected": True, "visibility_ok": False, "disclaimer": EXERCISE_DISCLAIMER},
            )

        self.frames_detected += 1

        # Lock active arm during an active curl to prevent mid-rep flipping
        if self.state == STATE_EXTENDED and abs(l_arm_vis - r_arm_vis) > 0.05:
            self.active_side = "Left" if l_arm_vis >= r_arm_vis else "Right"
        side = self.active_side

        if side == "Left":
            sh, el, wr, hip = (
                landmarks[LEFT_SHOULDER, :3],
                landmarks[LEFT_ELBOW, :3],
                landmarks[LEFT_WRIST, :3],
                landmarks[LEFT_HIP, :3],
            )
        else:
            sh, el, wr, hip = (
                landmarks[RIGHT_SHOULDER, :3],
                landmarks[RIGHT_ELBOW, :3],
                landmarks[RIGHT_WRIST, :3],
                landmarks[RIGHT_HIP, :3],
            )

        raw_elbow = compute_angle_3d(sh, el, wr)
        if self.smoothed_elbow is None:
            self.smoothed_elbow = raw_elbow
        else:
            self.smoothed_elbow = (
                self.smoothing_alpha * raw_elbow + (1.0 - self.smoothing_alpha) * self.smoothed_elbow
            )
        elbow = round(self.smoothed_elbow, 1)

        # Hip-shoulder-elbow angle tracks upper-arm drift / shoulder swing
        shoulder_swing = round(compute_angle_3d(hip, sh, el), 1)

        cues: List[str] = []
        completed_rep: Optional[RepResult] = None

        if shoulder_swing > self.max_elbow_drift_angle:
            msg = "Keep elbow pinned — avoid shoulder swing"
            cues.append(msg)
            if self.state != STATE_EXTENDED and msg not in self.current_warnings:
                self.current_warnings.append(msg)

        if self.state != STATE_EXTENDED:
            self.max_drift_in_rep = max(self.max_drift_in_rep, shoulder_swing)

        # Two-threshold hysteresis FSM
        if self.state == STATE_EXTENDED:
            if elbow < self.start_curl_angle:
                self.state = STATE_CURLING
                self.rep_start_frame = frame_index
                self.rep_start_ts = timestamp_s
                self.inflection_frame = frame_index
                self.min_elbow_in_rep = elbow
                self.max_drift_in_rep = shoulder_swing
                self.current_warnings = list(cues)
                if not cues:
                    cues.append("Curl smoothly — keep elbow close to ribs")
            elif not cues:
                cues.append("Ready — extend arm fully and curl up")

        elif self.state == STATE_CURLING:
            if elbow <= self.min_elbow_in_rep:
                self.min_elbow_in_rep = elbow
                self.inflection_frame = frame_index
            elif elbow > self.min_elbow_in_rep + 5.0:
                self.state = STATE_TOP if elbow <= self.partial_top_angle else STATE_LOWERING

        elif self.state == STATE_TOP:
            if elbow <= self.min_elbow_in_rep:
                self.min_elbow_in_rep = elbow
                self.inflection_frame = frame_index
            elif elbow > self.min_elbow_in_rep + 6.0:
                self.state = STATE_LOWERING
                if not cues:
                    cues.append("Lower slowly to full extension")

        elif self.state == STATE_LOWERING:
            if elbow <= self.min_elbow_in_rep:
                self.min_elbow_in_rep = elbow
                self.inflection_frame = frame_index
            if elbow >= self.extended_angle:
                dur = max(timestamp_s - self.rep_start_ts, 0.0)
                rom = self.extended_angle - self.min_elbow_in_rep
                if dur >= self.min_rep_duration and rom >= self.min_rom:
                    self.rep_count += 1
                    if self.min_elbow_in_rep <= self.target_top_angle:
                        depth_q = "Full Curl"
                    elif self.min_elbow_in_rep <= self.partial_top_angle:
                        depth_q = "Partial"
                    else:
                        depth_q = "Shallow"
                        self.current_warnings.append("Curl wrist higher toward shoulder")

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
                            "model_version": "bicep_curls_geom_v1",
                            "prob_good": None,
                            "label": None,
                            "confidence_flag": None,
                            "reason": "Rule-based geometric analyzer (not ML-trained).",
                            "disclaimer": EXERCISE_DISCLAIMER,
                        },
                        extra={
                            "min_elbow_angle": round(self.min_elbow_in_rep, 1),
                            "max_shoulder_swing": round(self.max_drift_in_rep, 1),
                            "max_torso_incline": round(self.max_drift_in_rep, 1),
                            "active_side": side,
                        },
                    )
                    self.completed_reps.append(completed_rep)
                    cues.append(f"Curl {self.rep_count} complete ({depth_q})")
                self.state = STATE_EXTENDED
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
                "shoulder_swing_angle": shoulder_swing,
                "active_side": side,
                "disclaimer": EXERCISE_DISCLAIMER,
            },
            completed_rep=completed_rep,
        )

    def finalize_session(self) -> SessionSummary:
        duration = max(self.last_ts - (self.first_ts or 0.0), 0.0)
        valid_reps = sum(1 for r in self.completed_reps if r.depth_quality == "Full Curl")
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
