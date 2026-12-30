"""MediaPipe PoseLandmarker wrapper using the packaged `pose_landmarker_lite.task`."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from backend.config import POSE_LANDMARKER_PATH


class PoseLandmarkerService:
    """Thread-safe PoseLandmarker wrapper returning `(33, 5)` float32 landmark arrays."""

    def __init__(
        self,
        model_path: Path = POSE_LANDMARKER_PATH,
        min_pose_detection_confidence: float = 0.5,
        min_pose_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"MediaPipe model not found: {self.model_path}")

        self._lock = threading.Lock()
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_pose_presence_confidence=min_pose_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect_bgr(self, bgr_frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect 33 pose landmarks from an OpenCV BGR image.

        Returns:
            Float32 array of shape `(33, 5)` with `(x, y, z, visibility, presence)`,
            or None if no pose is detected.
        """
        if bgr_frame is None or bgr_frame.size == 0:
            return None
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with self._lock:
            result = self._landmarker.detect(mp_image)

        if not result.pose_landmarks:
            return None

        raw = result.pose_landmarks[0]
        if len(raw) != 33:
            return None

        arr = np.empty((33, 5), dtype=np.float32)
        for i, lm in enumerate(raw):
            vis = getattr(lm, "visibility", 1.0)
            pres = getattr(lm, "presence", 1.0)
            arr[i, 0] = float(lm.x)
            arr[i, 1] = float(lm.y)
            arr[i, 2] = float(lm.z)
            arr[i, 3] = float(1.0 if vis is None else vis)
            arr[i, 4] = float(1.0 if pres is None else pres)
        return arr

    def detect_image_bytes(self, data: bytes) -> Optional[np.ndarray]:
        """Decode JPEG/PNG bytes and detect pose landmarks."""
        if not data:
            return None
        buf = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            return None
        return self.detect_bgr(frame)

    def close(self) -> None:
        with self._lock:
            if hasattr(self._landmarker, "close"):
                self._landmarker.close()
