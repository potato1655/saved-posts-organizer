"""Local observability dashboard static serving and protected API endpoints."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response

from app.auth import require_api_token
from app.budget import get_budget_status
from app.pipeline.media import IMAGE_EXTENSIONS, MediaSecurityError, _safe_post_cache_dir, validate_cached_media_file

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"

ALLOWED_ASSETS: dict[str, tuple[str, str]] = {
    "dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "dashboard.js": ("dashboard.js", "application/javascript; charset=utf-8"),
    "render_utils.js": ("render_utils.js", "application/javascript; charset=utf-8"),
}

ui_router = APIRouter(tags=["dashboard-ui"])
api_router = APIRouter(prefix="/dashboard/api", tags=["dashboard-api"], dependencies=[Depends(require_api_token)])


def _find_valid_thumbnail(cache_root: Path, post_id: str) -> Path | None:
    try:
        post_dir = _safe_post_cache_dir(cache_root, post_id)
    except MediaSecurityError:
        return None
    if not post_dir.exists():
        return None

    # Prefer cached post images first, then extracted video frames
    candidates: list[Path] = []
    candidates.extend(sorted(p for p in post_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS))
    frames_dir = post_dir / "frames"
    if frames_dir.exists():
        candidates.extend(sorted(p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS))

    for cand in candidates:
        try:
            kind, _ext = validate_cached_media_file(cand)
            if kind == "image":
                return cand
        except MediaSecurityError:
            continue
    return None


@ui_router.get("/dashboard", response_class=HTMLResponse)
def dashboard_index() -> Response:
    index_path = DASHBOARD_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@ui_router.get("/dashboard/assets/{asset_name}")
def dashboard_asset(asset_name: str) -> Response:
    entry = ALLOWED_ASSETS.get(asset_name)
    if not entry:
        raise HTTPException(status_code=404, detail="Asset not found")
    filename, media_type = entry
    target = DASHBOARD_DIR / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="Asset file missing")
    return Response(content=target.read_text(encoding="utf-8"), media_type=media_type)


@api_router.get("/summary")
def dashboard_summary(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    settings = request.app.state.settings
    counts = db.get_dashboard_counts()
    budget = get_budget_status(db, settings)

    req_pct = (
        round((budget.monthly_requests_used / budget.monthly_request_budget) * 100, 1)
        if budget.monthly_request_budget > 0
        else 100.0
    )
    tok_pct = (
        round((budget.monthly_tokens_used / budget.monthly_token_budget) * 100, 1)
        if budget.monthly_token_budget > 0
        else 100.0
    )
    if not budget.llm_budget_remaining:
        budget_warning = "exceeded"
    elif req_pct >= 80.0 or tok_pct >= 80.0:
        budget_warning = "approaching_limit"
    else:
        budget_warning = None

    recent_posts, _ = db.list_post_summaries(limit=5, offset=0)
    recent_completed_jobs, _ = db.list_jobs_paginated(status="completed", limit=5, offset=0)
    recent_failures = db.list_recent_failures(limit=5)
    provider_obs = db.get_provider_observability(recent_limit=20)
    has_configured_limits = any(
        val is not None
        for val in (settings.gemini_rpm_limit, settings.gemini_tpm_limit, settings.gemini_rpd_limit)
    )

    return {
        "post_counts": counts["posts"],
        "platform_counts": counts.get("platforms", {}),
        "job_counts": counts["jobs"],
        "budget": {
            "monthly_requests_used": budget.monthly_requests_used,
            "monthly_request_budget": budget.monthly_request_budget,
            "monthly_requests_remaining": max(0, budget.monthly_request_budget - budget.monthly_requests_used),
            "monthly_tokens_used": budget.monthly_tokens_used,
            "monthly_token_budget": budget.monthly_token_budget,
            "monthly_tokens_remaining": max(0, budget.monthly_token_budget - budget.monthly_tokens_used),
            "llm_budget_remaining": budget.llm_budget_remaining,
            "request_pct": req_pct,
            "token_pct": tok_pct,
            "budget_warning": budget_warning,
            "daily_moves_used": budget.daily_moves_used,
            "daily_move_cap": budget.daily_move_cap,
        },
        "system": {
            "health": "ok" if db.ping() else "degraded",
            "db_ok": db.ping(),
            "provider_mode": settings.llm_provider,
            "gemini_configured": bool(settings.gemini_api_key.strip()),
            "gemini_model": settings.gemini_model,
            "ollama_enabled": settings.ollama_enabled,
            "ollama_fallback_enabled": settings.ollama_fallback_enabled,
            "ollama_base_url": settings.ollama_base_url if settings.ollama_enabled else None,
            "ollama_model": settings.ollama_model if settings.ollama_enabled else None,
            "ollama_text_model": settings.ollama_text_model if settings.ollama_enabled else None,
            "local_only_mode": settings.local_only_mode,
            "debug_mode": settings.debug_mode,
        },
        "providers": {
            "configured": {
                "provider_mode": settings.llm_provider,
                "gemini_configured": bool(settings.gemini_api_key.strip()),
                "primary_gemini_model": settings.gemini_model,
                "ollama_enabled": settings.ollama_enabled,
                "ollama_fallback_enabled": settings.ollama_fallback_enabled,
                "ollama_base_url": settings.ollama_base_url if settings.ollama_enabled else None,
                "ollama_vision_model": settings.ollama_model if settings.ollama_enabled else None,
                "ollama_text_model": settings.ollama_text_model if settings.ollama_enabled else None,
                "local_only_mode": settings.local_only_mode,
            },
            "configured_provider_limits": {
                "source": "user_configured" if has_configured_limits else "not_configured",
                "rpm_limit": settings.gemini_rpm_limit,
                "tpm_limit": settings.gemini_tpm_limit,
                "rpd_limit": settings.gemini_rpd_limit,
                "note": "User-entered Google AI Studio limits only; leave unset if unknown (never estimated or invented).",
            },
            "observed_usage": provider_obs["observed_windows"],
            "per_provider_model": provider_obs["per_provider_model"],
            "last_success": provider_obs["last_success"],
            "latest_error": provider_obs["latest_error"],
            "active_cooldowns": provider_obs["active_cooldowns"],
            "recent_events": provider_obs["recent_events"],
        },
        "recent_completed_jobs": recent_completed_jobs,
        "recent_captured_posts": recent_posts,
        "recent_failures": recent_failures,
    }


@api_router.get("/posts")
def dashboard_posts(
    request: Request,
    status: str = Query(default="all"),
    platform: str = Query(default="all"),
    q: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    db = request.app.state.db
    settings = request.app.state.settings
    cache_root = settings.resolve_path(settings.media_cache_dir)

    offset = (page - 1) * page_size
    items, total = db.list_post_summaries(
        status=status,
        platform=platform,
        query=q,
        limit=page_size,
        offset=offset,
    )

    llm_map = db.summarize_post_llm_usage([item["id"] for item in items])
    for item in items:
        has_thumb = _find_valid_thumbnail(cache_root, item["id"]) is not None
        item["has_thumbnail"] = has_thumb
        item["thumbnail_url"] = f"/dashboard/api/posts/{item['id']}/thumbnail" if has_thumb else None
        item["llm_usage"] = llm_map.get(
            item["id"],
            {
                "providers": [],
                "models": [],
                "total_calls": 0,
                "actual_tokens": 0,
                "fallback_used": False,
                "mode_label": "No LLM",
            },
        )

    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


@api_router.get("/posts/{post_id}")
def dashboard_post_detail(post_id: str, request: Request) -> dict[str, Any]:
    db = request.app.state.db
    settings = request.app.state.settings
    post = db.get_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")

    cache_root = settings.resolve_path(settings.media_cache_dir)
    has_thumb = _find_valid_thumbnail(cache_root, post_id) is not None
    jobs, _ = db.list_jobs_paginated(limit=100, offset=0)
    post_jobs = [j for j in jobs if j["post_id"] == post_id]

    detail = dict(post)
    detail.pop("embedding", None)
    detail["has_thumbnail"] = has_thumb
    detail["thumbnail_url"] = f"/dashboard/api/posts/{post_id}/thumbnail" if has_thumb else None
    detail["jobs"] = post_jobs
    detail["llm_usage"] = db.summarize_post_llm_usage([post_id]).get(
        post_id,
        {
            "providers": [],
            "models": [],
            "total_calls": 0,
            "actual_tokens": 0,
            "fallback_used": False,
            "mode_label": "No LLM",
        },
    )
    detail["provider_events"] = db.get_post_provider_events(post_id, limit=30)
    return detail


@api_router.get("/posts/{post_id}/thumbnail")
def dashboard_post_thumbnail(post_id: str, request: Request) -> Response:
    db = request.app.state.db
    settings = request.app.state.settings
    if not db.get_post(post_id):
        raise HTTPException(status_code=404, detail="Post not found")
    cache_root = settings.resolve_path(settings.media_cache_dir)
    thumb = _find_valid_thumbnail(cache_root, post_id)
    if not thumb:
        raise HTTPException(status_code=404, detail="No cached thumbnail available")
    return FileResponse(path=str(thumb))


@api_router.get("/jobs")
def dashboard_jobs(
    request: Request,
    status: str = Query(default="all"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=30, ge=1, le=100),
) -> dict[str, Any]:
    db = request.app.state.db
    counts = db.get_dashboard_counts()["jobs"]
    offset = (page - 1) * page_size
    items, total = db.list_jobs_paginated(status=status, limit=page_size, offset=offset)
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    return {
        "counts": counts,
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }
