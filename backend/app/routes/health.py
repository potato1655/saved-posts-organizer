"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.models import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    db = request.app.state.db
    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        db_ok=db.ping(),
        provider_mode=settings.llm_provider,
        queue_depth=db.queue_depth(),
        debug_mode=settings.debug_mode,
        local_only_mode=settings.local_only_mode,
        auth_required=True,
    )
