"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.db import Database
from app.logging_setup import get_stage_logger, setup_logging
from app.providers.router import ProviderRouter
from app.queue import QueueWorker
from app.routes import collections, debug, health, posts, stats


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    setup_logging(cfg.log_level)

    db = Database(cfg.resolve_path(cfg.db_path))
    db.init_schema()
    router = ProviderRouter(settings=cfg, db=db)
    worker = QueueWorker(db=db, settings=cfg, router=router)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log = get_stage_logger("startup")
        log.info("Backend starting", extra={"db_path": str(db.db_path), "provider_mode": cfg.llm_provider})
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
    app.state.db = db
    app.state.worker = worker

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(posts.router)
    app.include_router(collections.router)
    app.include_router(stats.router)
    app.include_router(debug.router)
    return app


app = create_app()
