"""AYUSETU v2 FastAPI Application Entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend import __version__
from backend.auth import purge_expired_sessions
from backend.config import (
    ALLOWED_ORIGINS,
    MODEL_VERSION,
    PRIMARY_MODEL_KEY,
    RESEARCH_DISCLAIMER,
    TRAINING_FPS,
)
from backend.database import init_db
from backend.routers import analysis, auth, exercises, platform, reports, surya
from backend.services.ml_inference import SquatQualityInferenceService

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db_path = getattr(app.state, "db_path", None)
        init_db(db_path)
        purged = purge_expired_sessions(db_path=db_path)
        if purged:
            logger.info("Purged %d expired auth session(s) on startup.", purged)

        if getattr(app.state, "ml_service", None) is None:
            app.state.ml_service = SquatQualityInferenceService(verify_checksums=True)
            logger.info(
                "Verified & loaded Phase 6.5 models: %s",
                app.state.ml_service.available_models,
            )

        yield

        pose_svc = getattr(app.state, "pose_service", None)
        if pose_svc is not None and hasattr(pose_svc, "close"):
            pose_svc.close()

    app = FastAPI(
        title="AYUSETU Biomechanical Movement API",
        version=__version__,
        description=(
            "Modular exercise assessment backend combining rule-based FSM coaching "
            "with Phase 6.5 weak-label research ML scoring (not clinically validated)."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    app.include_router(auth.router)
    app.include_router(analysis.router)
    app.include_router(surya.router)
    app.include_router(exercises.router)
    app.include_router(platform.router)
    app.include_router(reports.router)

    @app.get("/api/health", tags=["system"])
    def health() -> Dict[str, Any]:
        ml = getattr(app.state, "ml_service", None)
        return {
            "status": "ok",
            "version": __version__,
            "primary_model_key": PRIMARY_MODEL_KEY,
            "available_models": ml.available_models if ml else [],
            "model_version": MODEL_VERSION,
            "training_fps": TRAINING_FPS,
            "disclaimer": RESEARCH_DISCLAIMER,
        }

    return app


app = create_app()
