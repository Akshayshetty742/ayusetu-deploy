"""Rule-based geometric Plank hold-timer analyzer (`ExerciseAnalyzer`).

NOT clinically validated and NOT ML-trained. Does not reuse squat ML models.
Accumulates active hold time (in seconds) only while shoulder-hip-ankle stays
near horizontal (~160°-180°). Uses two-threshold hysteresis to prevent flicker
and pauses the timer with explicit warnings on hip sag or hip pike.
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
    signed_hip_deviation,
)

EXERCISE_DISCLAIMER = (
    "Geometric rule-based analyzer — not clinically validated or ML-trained."
)

STATE_READY = "READY"
STATE_HOLDING = "HOLDING"
STATE_PAUSED = "PAUSED"


@register_analyzer
class PlankAnalyzer(ExerciseAnalyzer):
    """Rule-based geometric 3D Plank hold-timer & posture verifier."""

    exercise_key = "plank"
    display_name = "Plank (Hold Timer)"
    supported_modes = ["webcam", "upload"]
    uses_sequence_pipeline = False

    def __init__(
        self,
        *,
        enter_hold_angle: float = 160.0,
        exit_hold_angle: float = 155.0,
        hip_dev_enter: float = 0.08,
        hip_dev_exit: float = 0.095,
        max_slope_ratio: float = 0.75,
        min_horizontal_dx: float = 0.10,
        min_segment_seconds: float = 1.0,
        smoothing_alpha: float = 0.60,
        min_visibility: float = 0.45,
        max_dt_seconds: float = 1.0,
    ) -> None:
        self.enter_hold_angle = enter_hold_angle
        self.exit_hold_angle = exit_hold_angle
        self.hip_dev_enter = hip_dev_enter
        self.hip_dev_exit = hip_dev_exit
        self.max_slope_ratio = max_slope_ratio
        self.min_horizontal_dx = min_horizontal_dx
        self.min_segment_seconds = min_segment_seconds
        self.smoothing_alpha = smoothing_alpha
        self.min_visibility = min_visibility
        self.max_dt_seconds = max_dt_seconds
        self.reset(fps=15.0)

    def reset(self, fps: float = 15.0) -> None:
        self.fps = float(fps) if fps and fps > 0 else 15.0
        self.state = STATE_READY
        self.active_side = "Left"
        self.smoothed_body_line: Optional[float] = None
        self.hold_seconds = 0.0
        self.longest_hold_seconds = 0.0
        self.segment_count = 0
        self.segment_start_frame = 0
        self.segment_start_ts = 0.0
        self.segment_duration = 0.0
        self.segment_min_body_line = 180.0
        self.segment_warnings: List[str] = []
        self.completed_segments: List[RepResult] = []
        self.prev_ts: Optional[float] = None
        self.first_ts: Optional[float] = None
        self.last_ts = 0.0
        self.frames_seen = 0
        self.frames_detected = 0

    def _close_segment(self, end_frame: int, break_reason: Optional[str] = None) -> Optional[RepResult]:
        if break_reason and break_reason not in self.segment_warnings:
            self.segment_warnings.append(break_reason)
        seg_dur = round(self.segment_duration, 2)
        result: Optional[RepResult] = None
        if seg_dur >= self.min_segment_seconds:
            self.segment_count += 1
            self.longest_hold_seconds = max(self.longest_hold_seconds, seg_dur)
            result = RepResult(
                rep_number=self.segment_count,
                exercise_name=self.exercise_key,
                start_frame=self.segment_start_frame,
                inflection_frame=end_frame,
                end_frame=end_frame,
                duration_seconds=seg_dur,
                min_primary_angle=round(self.segment_min_body_line, 1),
                depth_quality="Valid Hold",
                warnings=list(self.segment_warnings),
                ml_result={
                    "status": "unavailable",
                    "model_key": "geometric_rule_verifier",
                    "model_version": "plank_geom_v1",
                    "prob_good": None,
                    "label": None,
                    "confidence_flag": None,
                    "reason": "Rule-based geometric hold timer (not ML-trained).",
                    "disclaimer": EXERCISE_DISCLAIMER,
                },
                extra={
                    "min_body_line_angle": round(self.segment_min_body_line, 1),
                    "hold_seconds": seg_dur,
                    "active_side": self.active_side,
                },
            )
            self.completed_segments.append(result)
        self.segment_duration = 0.0
        self.segment_min_body_line = 180.0
        self.segment_warnings = []
        return result

    def process_landmarks(
        self,
        landmarks: Optional[np.ndarray],
        frame_index: int,
        timestamp_s: float,
    ) -> FrameAnalysis:
        self.frames_seen += 1
        if self.first_ts is None:
            self.first_ts = timestamp_s
        dt = 0.0
        if self.prev_ts is not None:
            dt = max(0.0, min(timestamp_s - self.prev_ts, self.max_dt_seconds))
        self.prev_ts = timestamp_s
        self.last_ts = timestamp_s

        if landmarks is None or landmarks.shape != (33, 5):
            closed = None
            if self.state == STATE_HOLDING:
                closed = self._close_segment(frame_index, "Paused — body left camera frame")
                self.state = STATE_PAUSED
            return FrameAnalysis(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                phase=self.state,
                rep_count=self.segment_count,
                cues=["Position camera sideways showing full body horizontally."],
                metrics={
                    "landmarks_detected": False,
                    "hold_seconds": round(self.hold_seconds, 2),
                    "timer_running": False,
                    "is_hold_exercise": True,
                    "disclaimer": EXERCISE_DISCLAIMER,
                },
                completed_rep=closed,
            )

        l_vis = (
            float(landmarks[LEFT_SHOULDER, 3])
            + float(landmarks[LEFT_HIP, 3])
            + float(landmarks[LEFT_ANKLE, 3])
        ) / 3.0
        r_vis = (
            float(landmarks[RIGHT_SHOULDER, 3])
            + float(landmarks[RIGHT_HIP, 3])
            + float(landmarks[RIGHT_ANKLE, 3])
        ) / 3.0
        if max(l_vis, r_vis) < self.min_visibility:
            closed = None
            if self.state == STATE_HOLDING:
                closed = self._close_segment(frame_index, "Paused — body partially occluded")
                self.state = STATE_PAUSED
            return FrameAnalysis(
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                phase=self.state,
                rep_count=self.segment_count,
                cues=["Body partially occluded — adjust side camera angle."],
                metrics={
                    "landmarks_detected": True,
                    "visibility_ok": False,
                    "hold_seconds": round(self.hold_seconds, 2),
                    "timer_running": False,
                    "is_hold_exercise": True,
                    "disclaimer": EXERCISE_DISCLAIMER,
                },
                completed_rep=closed,
            )

        self.frames_detected += 1

        if self.state != STATE_HOLDING and abs(l_vis - r_vis) > 0.08:
            self.active_side = "Left" if l_vis >= r_vis else "Right"
        side = self.active_side
        if side == "Left":
            sh, hip, ank = (
                landmarks[LEFT_SHOULDER, :3],
                landmarks[LEFT_HIP, :3],
                landmarks[LEFT_ANKLE, :3],
            )
        else:
            sh, hip, ank = (
                landmarks[RIGHT_SHOULDER, :3],
                landmarks[RIGHT_HIP, :3],
                landmarks[RIGHT_ANKLE, :3],
            )

        raw_body_line = compute_angle_3d(sh, hip, ank)
        if self.smoothed_body_line is None:
            self.smoothed_body_line = raw_body_line
        else:
            self.smoothed_body_line = (
                self.smoothing_alpha * raw_body_line
                + (1.0 - self.smoothing_alpha) * self.smoothed_body_line
            )
        body_line = round(self.smoothed_body_line, 1)

        dx = abs(float(ank[0] - sh[0]))
        dy = abs(float(ank[1] - sh[1]))
        is_horizontal = dx >= self.min_horizontal_dx and (dy / max(dx, EPSILON)) <= self.max_slope_ratio
        hip_dev = 0.0 if dx < 0.08 else signed_hip_deviation(sh, hip, ank)

        cues: List[str] = []
        alignment_status = "aligned"
        break_reason: Optional[str] = None

        # Hysteresis thresholds depend on whether timer is already running
        angle_thresh = self.exit_hold_angle if self.state == STATE_HOLDING else self.enter_hold_angle
        dev_thresh = self.hip_dev_exit if self.state == STATE_HOLDING else self.hip_dev_enter

        if not is_horizontal:
            alignment_status = "poor_camera_angle"
            break_reason = "Turn sideways and hold a horizontal plank line"
            cues.append(break_reason)
        elif hip_dev > dev_thresh:
            alignment_status = "hip_sag"
            break_reason = "Hips sagging — engage core and lift hips"
            cues.append(break_reason)
        elif hip_dev < -dev_thresh:
            alignment_status = "hip_pike"
            break_reason = "Hips too high — lower into a straight plank"
            cues.append(break_reason)
        elif body_line < angle_thresh:
            alignment_status = "misaligned"
            break_reason = "Straighten shoulder-hip-ankle line (160°–180°)"
            cues.append(break_reason)

        closed_segment: Optional[RepResult] = None
        timer_running = False

        if alignment_status == "aligned":
            timer_running = True
            if self.state != STATE_HOLDING:
                self.state = STATE_HOLDING
                self.segment_start_frame = frame_index
                self.segment_start_ts = timestamp_s
                self.segment_duration = 0.0
                self.segment_min_body_line = body_line
                self.segment_warnings = []
            else:
                self.hold_seconds += dt
                self.segment_duration += dt
                self.segment_min_body_line = min(self.segment_min_body_line, body_line)
            cues.append(f"Hold steady — {self.hold_seconds:.1f}s")
        else:
            if self.state == STATE_HOLDING:
                closed_segment = self._close_segment(frame_index, break_reason)
                self.state = STATE_PAUSED
            elif self.state == STATE_READY:
                self.state = STATE_READY

        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            phase=self.state,
            rep_count=self.segment_count,
            primary_angle_deg=body_line,
            cues=cues,
            metrics={
                "landmarks_detected": True,
                "visibility_ok": True,
                "body_line_angle": body_line,
                "hip_deviation": round(hip_dev, 3),
                "alignment_status": alignment_status,
                "is_horizontal": is_horizontal,
                "hold_seconds": round(self.hold_seconds, 2),
                "current_segment_seconds": round(self.segment_duration, 2),
                "timer_running": timer_running,
                "is_hold_exercise": True,
                "active_side": side,
                "disclaimer": EXERCISE_DISCLAIMER,
            },
            completed_rep=closed_segment,
        )

    def finalize_session(self) -> SessionSummary:
        if self.state == STATE_HOLDING and self.segment_duration >= self.min_segment_seconds:
            self._close_segment(self.frames_seen - 1, None)
            self.state = STATE_READY

        elapsed = max(self.last_ts - (self.first_ts or 0.0), 0.0)
        hold_total = round(self.hold_seconds, 2)
        longest = round(max(self.longest_hold_seconds, hold_total if not self.completed_segments else 0.0), 2)
        effective_fps = (
            self.frames_seen / elapsed if elapsed > 0.5 and self.frames_seen > 1 else self.fps
        )
        return SessionSummary(
            exercise_name=self.exercise_key,
            total_reps=len(self.completed_segments),
            valid_reps=len(self.completed_segments),
            duration_seconds=hold_total,
            capture_fps=round(effective_fps, 2),
            reps=list(self.completed_segments),
            metadata={
                "verifier_type": "geometric_rule_based_not_ml",
                "is_hold_exercise": True,
                "hold_seconds": hold_total,
                "longest_hold_seconds": longest,
                "session_elapsed_seconds": round(elapsed, 2),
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
