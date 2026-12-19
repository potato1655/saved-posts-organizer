"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.auth import require_api_token, resolve_or_create_api_token
from app.config import Settings, get_settings
from app.db import Database
from app.logging_setup import get_stage_logger, setup_logging
from app.providers.router import ProviderRouter
from app.queue import QueueWorker
from app.routes import collections, dashboard, debug, health, posts, stats


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    setup_logging(cfg.log_level)

    api_token = resolve_or_create_api_token(cfg)
    db = Database(cfg.resolve_path(cfg.db_path))
    db.init_schema()
    router = ProviderRouter(settings=cfg, db=db)
    worker = QueueWorker(db=db, settings=cfg, router=router)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log = get_stage_logger("startup")
        log.info(
            "Backend starting",
            extra={
                "db_path": str(db.db_path),
                "provider_mode": cfg.llm_provider,
                "local_only_mode": cfg.local_only_mode,
                "debug_mode": cfg.debug_mode,
            },
        )
        if cfg.enable_background_worker:
            worker.start()
        yield
        worker.stop()
        log.info("Backend shutting down")

    app = FastAPI(
        title="Saved Posts Organizer API",
        version="0.1.0",
        description="Local backend for analyzing, grouping, fact-checking, and organizing saved Instagram posts.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.api_token = api_token
    app.state.db = db
    app.state.worker = worker

    # Note: CORS is NOT an authentication mechanism; all sensitive routes enforce require_api_token.
    cors_kwargs: dict = {
        "allow_credentials": False,
        "allow_methods": ["GET", "POST", "PATCH", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization", "X-API-Token"],
    }
    if cfg.allowed_origins:
        cors_kwargs["allow_origins"] = cfg.allowed_origins
    else:
        cors_kwargs["allow_origins"] = []
        cors_kwargs["allow_origin_regex"] = r"^chrome-extension://[a-p]{32}$"

    app.add_middleware(CORSMiddleware, **cors_kwargs)

    auth_deps = [Depends(require_api_token)]
    app.include_router(health.router)
    app.include_router(dashboard.ui_router)
    app.include_router(dashboard.api_router)
    app.include_router(posts.router, dependencies=auth_deps)
    app.include_router(collections.router, dependencies=auth_deps)
    app.include_router(stats.router, dependencies=auth_deps)
    app.include_router(debug.router, dependencies=auth_deps)
    return app


app = create_app()
