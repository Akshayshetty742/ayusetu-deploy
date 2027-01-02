"""Biomechanics geometry helpers matching Phase 6.4 clean v2 definitions."""

from __future__ import annotations

import numpy as np

# MediaPipe Pose 33-landmark indices
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

CORE_INDICES = [
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
]

LOWER_BODY_INDICES = [
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
]

EPSILON = 1e-7


def compute_angle_3d(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute 3D interior angle at vertex p2 formed by p1 -> p2 -> p3 in degrees."""
    v1 = p1 - p2
    v2 = p3 - p2
    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if norm1 < EPSILON or norm2 < EPSILON:
        return 180.0
    cosine = float(np.dot(v1, v2) / (norm1 * norm2))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def compute_upright_coronal_tilt(mid_sh: np.ndarray, mid_hip: np.ndarray) -> float:
    """Compute coronal torso tilt relative to upward vertical [0, -1] in degrees.

    Called after masking inverted torso frames (dy > 0). Returns signed degrees
    in [-90, 90] where 0 is perfectly upright.
    """
    dx = float(mid_sh[0] - mid_hip[0])
    dy = float(mid_sh[1] - mid_hip[1])  # negative when upright in image coords
    up = max(-dy, EPSILON)
    return float(np.degrees(np.arctan2(dx, up)))


def compute_dimensionless_jerk(y_traj: np.ndarray, fps: float) -> float:
    """Compute log-transformed dimensionless jerk of vertical mid-hip trajectory."""
    n = len(y_traj)
    if n < 6 or fps <= 0:
        return 0.0
    duration = n / fps
    amplitude = float(np.ptp(y_traj))
    if amplitude < 1e-4:
        return 0.0
    dt = 1.0 / fps
    vel = np.gradient(y_traj, dt)
    acc = np.gradient(vel, dt)
    jerk = np.gradient(acc, dt)
    jerk_sq_int = float(np.sum(jerk ** 2) * dt)
    dj = (duration ** 5 / (amplitude ** 2 + EPSILON)) * jerk_sq_int
    return float(np.log10(max(dj, 0.0) + 1.0))


def signed_hip_deviation(sh: np.ndarray, hip: np.ndarray, ankle: np.ndarray) -> float:
    """Signed vertical deviation of hip relative to shoulder->ankle line (norm by body len).

    In MediaPipe image coords (y increases downward):
    - positive => hip DROPPED below line (hip sag)
    - negative => hip RAISED above line (hip pike)
    """
    dx = float(ankle[0] - sh[0])
    if abs(dx) < EPSILON:
        return 0.0
    t = max(0.0, min(1.0, float((hip[0] - sh[0]) / dx)))
    line_y = float(sh[1] + t * (ankle[1] - sh[1]))
    body_len = max(float(np.linalg.norm(ankle[:2] - sh[:2])), 0.05)
    return float((hip[1] - line_y) / body_len)
