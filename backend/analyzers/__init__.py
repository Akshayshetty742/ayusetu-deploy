"""Modular exercise analyzers package for AYUSETU v2.

Designed around `ExerciseAnalyzer` so future pipelines plug in cleanly:
- SquatAnalyzer (Stage 2 live/upload wiring, Phase 6.5 ML scoring)
- Surya Namaskar 12-pose sequence analyzer (Phase 8 slot)
- Lunges / Push-ups analyzers (Phase 9 slots)
"""

from backend.analyzers.base import (
    ExerciseAnalyzer,
    FrameAnalysis,
    RepResult,
    SessionSummary,
    get_analyzer_registry,
    register_analyzer,
)

__all__ = [
    "ExerciseAnalyzer",
    "FrameAnalysis",
    "RepResult",
    "SessionSummary",
    "get_analyzer_registry",
    "register_analyzer",
]
