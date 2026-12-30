"""Modular ExerciseAnalyzer base interface and registry.

Allows future multi-exercise pipelines to plug into the same FastAPI backend,
database tables, and frontend UI without modifying core infrastructure:
- `squat` (active — Phase 6.5 clean v2 + FSM)
- `surya_namaskar` (reserved — Phase 8 12-pose sequence pipeline)
- `lunge` / `push_up` (reserved — Phase 9 validated analyzers)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type

import numpy as np


@dataclass
class FrameAnalysis:
    """Per-frame real-time analysis output from any ExerciseAnalyzer."""

    frame_index: int
    timestamp_s: float
    phase: str
    rep_count: int
    primary_angle_deg: Optional[float] = None
    cues: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    completed_rep: Optional["RepResult"] = None


@dataclass
class RepResult:
    """Completed repetition output combining rule-based checks + optional ML score."""

    rep_number: int
    exercise_name: str
    start_frame: int
    inflection_frame: Optional[int]
    end_frame: int
    duration_seconds: float
    min_primary_angle: Optional[float] = None
    depth_quality: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    features: Optional[Dict[str, float]] = None
    ml_result: Optional[Dict[str, Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionSummary:
    """Aggregate summary emitted at session end."""

    exercise_name: str
    total_reps: int
    valid_reps: int
    duration_seconds: float
    capture_fps: Optional[float]
    reps: List[RepResult] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ExerciseAnalyzer(ABC):
    """Abstract base interface for all AYUSETU exercise & sequence analyzers."""

    exercise_key: str = ""
    display_name: str = ""
    supported_modes: List[str] = ["webcam", "upload"]
    uses_sequence_pipeline: bool = False  # True for Surya Namaskar 12-pose flow

    @abstractmethod
    def reset(self, fps: float = 15.0) -> None:
        """Reset internal FSM/buffer state for a new session."""

    @abstractmethod
    def process_landmarks(
        self,
        landmarks: Optional[np.ndarray],
        frame_index: int,
        timestamp_s: float,
    ) -> FrameAnalysis:
        """Process a single frame's `(33, 5)` landmark array (or None if undetected)."""

    @abstractmethod
    def finalize_session(self) -> SessionSummary:
        """Flush state and return complete session summary."""


_ANALYZER_REGISTRY: Dict[str, Type[ExerciseAnalyzer]] = {}


def register_analyzer(cls: Type[ExerciseAnalyzer]) -> Type[ExerciseAnalyzer]:
    """Decorator to register an ExerciseAnalyzer subclass by `exercise_key`."""
    if not cls.exercise_key:
        raise ValueError(f"Analyzer class {cls.__name__} must define a non-empty exercise_key.")
    _ANALYZER_REGISTRY[cls.exercise_key] = cls
    return cls


def get_analyzer_registry() -> Dict[str, Type[ExerciseAnalyzer]]:
    """Return a copy of registered analyzers."""
    return dict(_ANALYZER_REGISTRY)
