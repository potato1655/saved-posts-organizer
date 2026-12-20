"""Local observability dashboard UI, session bootstrap auth, and protected API endpoints."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import secrets
from typing import Any
from urllib.parse import parse_qs

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

from app.auth import (
    DASHBOARD_COOKIE_NAME,
    authenticate_dashboard_request,
    hash_token,
    is_allowed_dashboard_origin,
    is_valid_local_host,
    require_api_token,
    require_dashboard_auth,
    require_dashboard_auth_mutating,
)
from app.budget import get_budget_status, serialize_budget_status
from app.containment import evaluate_analysis_dispatch
from app.db import AnalysisOwnershipConflictError
from app.providers.model_selector import ModelSelector
from app.providers.quota_ledger import TransactionalQuotaLedger
from app.queue import get_effective_processing_state
from app.pipeline.media import (
    IMAGE_EXTENSIONS,
    MediaSecurityError,
    _safe_post_cache_dir,
    validate_cached_media_file,
)
from app.pipeline.progress import build_initial_progress

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"
BOOTSTRAP_TTL_SECONDS = 60
SESSION_TTL_HOURS = 12

ALLOWED_ASSETS: dict[str, tuple[str, str]] = {
    "dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "dashboard.js": ("dashboard.js", "application/javascript; charset=utf-8"),
    "render_utils.js": ("render_utils.js", "application/javascript; charset=utf-8"),
}

ui_router = APIRouter(tags=["dashboard-ui"])
api_router = APIRouter(
    prefix="/dashboard/api",
    tags=["dashboard-api"],
    dependencies=[Depends(require_dashboard_auth)],
)


def _find_valid_thumbnail(cache_root: Path, post_id: str) -> tuple[Path | None, str | None]:
    """Returns (thumbnail_path, source_kind) where source_kind is 'image' or 'video_frame'."""
    try:
        post_dir = _safe_post_cache_dir(cache_root, post_id)
    except MediaSecurityError:
        return None, None
    if not post_dir.exists():
        return None, None

    direct_images = sorted(p for p in post_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    for cand in direct_images:
        try:
            kind, _ext = validate_cached_media_file(cand)
            if kind == "image":
                return cand, "image"
        except MediaSecurityError:
            continue

    frames_dir = post_dir / "frames"
    if frames_dir.exists():
        for cand in sorted(p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            try:
                kind, _ext = validate_cached_media_file(cand)
                if kind == "image":
                    return cand, "video_frame"
            except MediaSecurityError:
                continue
    return None, None


def _count_extracted_frames(cache_root: Path, post_id: str) -> int:
    try:
        post_dir = _safe_post_cache_dir(cache_root, post_id)
    except MediaSecurityError:
        return 0
    frames_dir = post_dir / "frames"
    if not frames_dir.exists() or not frames_dir.is_dir():
        return 0
    return sum(1 for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _build_media_evidence(cache_root: Path, post: dict[str, Any]) -> dict[str, Any]:
    post_id = str(post["id"])
    thumb_path, thumb_source = _find_valid_thumbnail(cache_root, post_id)
    frames_count = _count_extracted_frames(cache_root, post_id)
    unavailable = set(post.get("unavailable_layers") or [])
    media_type = str(post.get("media_type") or "unknown").lower()
    is_video_like = media_type in ("video", "reel")
    thumbnail_only = "thumbnail_only" in unavailable or (
        is_video_like and frames_count == 0 and thumb_path is not None and "video_frames" in unavailable
    )

    if frames_count > 0:
        kind = "video_frames"
        label = f"{frames_count} extracted video frame(s)"
    elif thumbnail_only:
        kind = "thumbnail_only"
        label = "Thumbnail only (video frames unavailable)"
    elif thumb_path is not None:
        kind = "images"
        label = "Cached post image preview"
    else:
        kind = "none"
        label = "No cached visual media"

    return {
        "has_thumbnail": thumb_path is not None,
        "thumbnail_source": thumb_source,
        "thumbnail_only": thumbnail_only,
        "frames_extracted_count": frames_count,
        "kind": kind,
        "label": label,
    }


def _resolve_post_llm_usage(post: dict[str, Any], llm_entry: dict[str, Any] | None) -> dict[str, Any]:
    if llm_entry is not None:
        return llm_entry

    status_val = str(post.get("status") or "pending_analysis")
    has_prior_analysis = bool(
        post.get("analyzed_at")
        or post.get("ai_summary")
        or status_val in ("analyzed", "needs_review")
    )
    if has_prior_analysis:
        label = "Historical usage unavailable"
    elif status_val == "failed":
        label = "Unavailable / Failed"
    else:
        label = "Pending / Not called"

    return {
        "providers": [],
        "models": [],
        "total_calls": 0,
        "success_calls": 0,
        "actual_tokens": 0,
        "fallback_used": False,
        "mode_label": label,
    }


@ui_router.get("/dashboard", response_class=HTMLResponse)
def dashboard_index(request: Request) -> Response:
    if not is_valid_local_host(request.headers.get("Host", "")):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid Host header")
    index_path = DASHBOARD_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found")
    return HTMLResponse(
        content=index_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
    )


@ui_router.get("/dashboard/assets/{asset_name}")
def dashboard_asset(asset_name: str, request: Request) -> Response:
    if not is_valid_local_host(request.headers.get("Host", "")):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid Host header")
    entry = ALLOWED_ASSETS.get(asset_name)
    if not entry:
        raise HTTPException(status_code=404, detail="Asset not found")
    filename, media_type = entry
    target = DASHBOARD_DIR / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="Asset file missing")
    return Response(content=target.read_text(encoding="utf-8"), media_type=media_type)


@ui_router.post("/dashboard/auth/bootstrap", dependencies=[Depends(require_api_token)])
def dashboard_auth_bootstrap(request: Request) -> dict[str, Any]:
    """
    Issues a single-use, short-lived bootstrap credential to an already Bearer-authenticated
    extension or local client. Never exposes the permanent API token.
    """
    host_header = request.headers.get("Host", "")
    if not is_valid_local_host(host_header):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid Host header")

    settings = request.app.state.settings
    origin = (request.headers.get("Origin") or "").strip().rstrip("/")
    if origin and not is_allowed_dashboard_origin(origin, settings, request_host=host_header):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Disallowed bootstrap Origin")

    bootstrap_token = secrets.token_urlsafe(32)
    expires_at = (datetime.now(timezone.utc) + timedelta(seconds=BOOTSTRAP_TTL_SECONDS)).isoformat()
    request.app.state.db.create_dashboard_bootstrap_token(
        token_hash=hash_token(bootstrap_token),
        origin=origin,
        expires_at=expires_at,
    )
    return {
        "bootstrap_token": bootstrap_token,
        "expires_in_seconds": BOOTSTRAP_TTL_SECONDS,
        "expires_at": expires_at,
        "exchange_path": "/dashboard/auth/exchange",
    }


@ui_router.post("/dashboard/auth/exchange")
async def dashboard_auth_exchange(request: Request) -> Response:
    """
    Atomically consumes a single-use bootstrap token and establishes an HttpOnly,
    SameSite=Lax, Path=/dashboard session cookie.
    """
    host_header = request.headers.get("Host", "")
    if not is_valid_local_host(host_header):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid Host header")

    settings = request.app.state.settings
    origin = (request.headers.get("Origin") or "").strip().rstrip("/")
    sec_fetch_mode = request.headers.get("Sec-Fetch-Mode", "")
    sec_fetch_dest = request.headers.get("Sec-Fetch-Dest", "")
    content_type = (request.headers.get("Content-Type") or "").lower()
    is_form_submit = "application/x-www-form-urlencoded" in content_type
    wants_html = is_form_submit or sec_fetch_dest.strip().lower() == "document"

    def _error_response(status_code: int, detail: str) -> Response:
        if wants_html:
            safe_detail = (
                detail.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            html = (
                "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
                "<meta name='referrer' content='no-referrer'>"
                "<title>Dashboard Sign-In Error</title>"
                "<style>body{font-family:system-ui,sans-serif;background:#0c1017;color:#e8eef7;"
                "display:grid;place-items:center;min-height:100vh;margin:0}"
                ".box{background:#131923;border:1px solid #273244;border-radius:10px;padding:22px;max-width:460px}"
                "a{color:#4c8dff}</style></head><body><div class='box'>"
                "<h2>Automatic Dashboard Sign-In Failed</h2>"
                f"<p>{safe_detail}</p>"
                "<p>You can still open the <a href='/dashboard'>Dashboard Manual Sign-In</a> "
                "and paste your <code>LOCAL_API_TOKEN</code>.</p>"
                "</div></body></html>"
            )
            return HTMLResponse(
                content=html,
                status_code=status_code,
                headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
            )
        raise HTTPException(status_code=status_code, detail=detail)

    if not is_allowed_dashboard_origin(
        origin,
        settings,
        request_host=host_header,
        allow_extension_form_null=True,
        sec_fetch_mode=sec_fetch_mode,
        sec_fetch_dest=sec_fetch_dest,
    ):
        return _error_response(
            status.HTTP_403_FORBIDDEN,
            "Missing or disallowed Origin for dashboard session exchange.",
        )

    raw_token = ""
    raw_bytes = await request.body()
    if len(raw_bytes) > 16384:
        return _error_response(status.HTTP_400_BAD_REQUEST, "Exchange payload too large.")
    body_text = raw_bytes.decode("utf-8", errors="replace")
    if "application/json" in content_type:
        try:
            body = json.loads(body_text or "{}")
            raw_token = str((body or {}).get("bootstrap_token") or "").strip()
        except Exception:
            raw_token = ""
    else:
        parsed_form = parse_qs(body_text, keep_blank_values=False)
        vals = parsed_form.get("bootstrap_token") or []
        raw_token = str(vals[0] if vals else "").strip()

    if not raw_token:
        return _error_response(status.HTTP_401_UNAUTHORIZED, "Missing bootstrap token.")

    consumed = request.app.state.db.consume_dashboard_bootstrap_token(hash_token(raw_token))
    if not consumed:
        return _error_response(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid, expired, or already-used bootstrap token.",
        )

    bound_origin = str(consumed.get("origin") or "").strip().rstrip("/")
    # Browser cross-scheme extension form POSTs serialize Origin="null" when Sec-Fetch-Mode=navigate;
    # any explicit non-null Origin must still strictly match the bootstrap requester's Origin.
    if bound_origin and origin != "null" and origin != bound_origin:
        return _error_response(
            status.HTTP_403_FORBIDDEN,
            "Bootstrap token Origin mismatch.",
        )

    session_token = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(24)
    expires_at = (datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)).isoformat()
    request.app.state.db.create_dashboard_session(
        session_hash=hash_token(session_token),
        csrf_token=csrf_token,
        origin=bound_origin or origin,
        expires_at=expires_at,
    )

    if wants_html:
        resp: Response = RedirectResponse(url="/dashboard", status_code=status.HTTP_303_SEE_OTHER)
    else:
        resp = JSONResponse(
            content={"authenticated": True, "auth_method": "session_cookie", "expires_at": expires_at}
        )

    resp.headers["Cache-Control"] = "no-store"
    resp.set_cookie(
        key=DASHBOARD_COOKIE_NAME,
        value=session_token,
        max_age=SESSION_TTL_HOURS * 3600,
        path="/dashboard",
        httponly=True,
        samesite="lax",
        secure=False,
    )
    return resp


@ui_router.get("/dashboard/api/auth/session")
def dashboard_session_status(request: Request) -> JSONResponse:
    """Checks whether the current browser has an active dashboard cookie session or Bearer auth."""
    if not is_valid_local_host(request.headers.get("Host", "")):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid Host header")
    try:
        auth_ctx = authenticate_dashboard_request(request, require_csrf=False)
        session = auth_ctx.get("session") or {}
        payload = {
            "authenticated": True,
            "auth_method": auth_ctx["auth_method"],
            "csrf_token": auth_ctx.get("csrf_token"),
            "expires_at": session.get("expires_at"),
        }
    except HTTPException:
        payload = {"authenticated": False, "auth_method": None, "csrf_token": None, "expires_at": None}
    return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})


@ui_router.post("/dashboard/auth/logout", dependencies=[Depends(require_dashboard_auth_mutating)])
def dashboard_logout(request: Request) -> Response:
    raw_cookie = (request.cookies.get(DASHBOARD_COOKIE_NAME) or "").strip()
    if raw_cookie:
        request.app.state.db.revoke_dashboard_session(hash_token(raw_cookie))
    resp = JSONResponse(content={"ok": True}, headers={"Cache-Control": "no-store"})
    resp.delete_cookie(key=DASHBOARD_COOKIE_NAME, path="/dashboard")
    return resp


@api_router.get("/summary")
def dashboard_summary(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    settings = request.app.state.settings
    cache_root = settings.resolve_path(settings.media_cache_dir)
    counts = db.get_dashboard_counts()
    budget = get_budget_status(db, settings)
    budget_payload = serialize_budget_status(budget)

    recent_posts, _ = db.list_post_summaries(limit=5, offset=0)
    recent_llm = db.summarize_post_llm_usage([p["id"] for p in recent_posts])
    for item in recent_posts:
        item["llm_usage"] = _resolve_post_llm_usage(item, recent_llm.get(item["id"]))
        item["media_evidence"] = _build_media_evidence(cache_root, item)

    recent_completed_jobs, _ = db.list_jobs_paginated(status="completed", limit=5, offset=0)
    recent_failures = db.list_recent_failures(limit=5)
    provider_obs = db.get_provider_observability(recent_limit=20)
    processing = get_effective_processing_state(db, settings, read_only=True)
    has_configured_limits = any(
        val is not None
        for val in (settings.gemini_rpm_limit, settings.gemini_tpm_limit, settings.gemini_rpd_limit)
    )
    ledger = TransactionalQuotaLedger(db, settings)
    selector = ModelSelector(db, settings, ledger)
    adaptive_snapshot = selector.build_catalog_status_snapshot()
    adaptive_snapshot["deferred_jobs_count"] = int(counts["jobs"].get("deferred", 0))
    adaptive_snapshot["retry_wait_jobs_count"] = int(counts["jobs"].get("retry_wait", 0))
    with db.connect() as conn:
        next_job_row = conn.execute(
            "SELECT MIN(next_run_at) AS next_at FROM analysis_jobs WHERE status IN ('queued', 'retry_wait')"
        ).fetchone()
    adaptive_snapshot["next_eligible_job_at"] = (
        str(next_job_row["next_at"]) if next_job_row is not None and next_job_row["next_at"] else None
    )

    return {
        "post_counts": counts["posts"],
        "platform_counts": counts.get("platforms", {}),
        "job_counts": counts["jobs"],
        "processing": processing,
        "budget": budget_payload,
        "adaptive_routing": adaptive_snapshot,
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
            "enable_background_worker": settings.enable_background_worker,
            "processing_state": processing["state"],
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
                "note": "User-entered Google AI Studio limits only; unset values are never invented.",
            },
            "observed_usage": provider_obs["observed_windows"],
            "per_provider_model": provider_obs["per_provider_model"],
            "last_success": provider_obs["last_success"],
            "latest_error": provider_obs["latest_error"],
            "active_cooldowns": provider_obs["active_cooldowns"],
            "suspensions": processing["active_suspensions"],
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
        evidence = _build_media_evidence(cache_root, item)
        item["has_thumbnail"] = evidence["has_thumbnail"]
        item["thumbnail_url"] = f"/dashboard/api/posts/{item['id']}/thumbnail" if evidence["has_thumbnail"] else None
        item["media_evidence"] = evidence
        item["llm_usage"] = _resolve_post_llm_usage(item, llm_map.get(item["id"]))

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
    evidence = _build_media_evidence(cache_root, post)
    post_jobs = db.get_post_jobs(post_id, limit=20)
    llm_map = db.summarize_post_llm_usage([post_id])
    checkpoints = db.get_stage_checkpoints(post_id)
    checkpoint_summary = [
        {
            "stage_key": k,
            "status": v["status"],
            "provider": v.get("provider"),
            "model": v.get("model"),
            "algorithm_version": v.get("algorithm_version"),
            "input_fingerprint": str(v.get("input_fingerprint") or "")[:12],
            "config_fingerprint": str(v.get("config_fingerprint") or "")[:12],
            "updated_at": v.get("updated_at"),
        }
        for k, v in checkpoints.items()
    ]

    detail = dict(post)
    detail.pop("embedding", None)
    detail["has_thumbnail"] = evidence["has_thumbnail"]
    detail["thumbnail_url"] = f"/dashboard/api/posts/{post_id}/thumbnail" if evidence["has_thumbnail"] else None
    detail["media_evidence"] = evidence
    detail["jobs"] = post_jobs
    detail["llm_usage"] = _resolve_post_llm_usage(post, llm_map.get(post_id))
    detail["provider_events"] = db.get_post_provider_events(post_id, limit=30)
    detail["stage_checkpoints"] = checkpoint_summary
    detail["media_assets"] = db.list_media_assets(post_id)
    return detail


@api_router.post("/posts/{post_id}/reanalyze", dependencies=[Depends(require_dashboard_auth_mutating)])
def dashboard_reanalyze_post(post_id: str, request: Request) -> Any:
    db = request.app.state.db
    settings = request.app.state.settings
    existing = db.get_post(post_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Post not found")

    queued_progress = build_initial_progress(
        captured_at=existing.get("created_at"),
        capture_detail="Re-analysis queued from local dashboard.",
    )
    try:
        job_id, updated = db.enqueue_reanalysis_safely(
            post_id,
            job_type="reanalysis",
            max_attempts=settings.queue_max_retries,
            progress=queued_progress,
        )
    except AnalysisOwnershipConflictError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
                "code": "analysis_in_progress",
                "post_id": post_id,
                "conflicting_job_id": exc.job_id,
            },
        )
    processing = evaluate_analysis_dispatch(db, settings)
    msg = (
        "Re-analysis queued."
        if processing["dispatch_allowed"]
        else f"Re-analysis queued, but dispatch is currently blocked ({processing['label']}: {processing.get('reason') or 'paused'})."
    )
    return {
        "ok": True,
        "post_id": post_id,
        "job_id": job_id,
        "status": (updated or existing)["status"],
        "reanalysis_in_progress": bool((updated or existing).get("reanalysis_in_progress")),
        "dispatch_allowed": bool(processing["dispatch_allowed"]),
        "processing_state": processing["state"],
        "message": msg,
    }


@api_router.get("/posts/{post_id}/thumbnail")
def dashboard_post_thumbnail(post_id: str, request: Request) -> Response:
    db = request.app.state.db
    settings = request.app.state.settings
    if not db.get_post(post_id):
        raise HTTPException(status_code=404, detail="Post not found")
    cache_root = settings.resolve_path(settings.media_cache_dir)
    thumb, _source = _find_valid_thumbnail(cache_root, post_id)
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
        "processing": get_effective_processing_state(db, request.app.state.settings, read_only=True),
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


@api_router.get("/worker/state")
def dashboard_worker_state(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    settings = request.app.state.settings
    return get_effective_processing_state(db, settings, read_only=True)


@api_router.post("/worker/pause", dependencies=[Depends(require_dashboard_auth_mutating)])
async def dashboard_worker_pause(request: Request) -> dict[str, Any]:
    reason = "Paused by user from dashboard"
    try:
        raw_body = await request.body()
        if raw_body:
            parsed = json.loads(raw_body.decode("utf-8"))
            if isinstance(parsed, dict) and parsed.get("reason"):
                reason = str(parsed["reason"]).strip()[:200] or reason
    except ValueError:
        pass
    db = request.app.state.db
    settings = request.app.state.settings
    db.set_analysis_paused(True, reason=reason)
    return {
        "ok": True,
        "processing": get_effective_processing_state(db, settings),
    }


@api_router.post("/worker/resume", dependencies=[Depends(require_dashboard_auth_mutating)])
def dashboard_worker_resume(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    settings = request.app.state.settings
    db.set_analysis_paused(False)
    return {
        "ok": True,
        "processing": get_effective_processing_state(db, settings),
    }


@api_router.post("/providers/{provider}/clear-suspension", dependencies=[Depends(require_dashboard_auth_mutating)])
def dashboard_clear_provider_suspension(provider: str, request: Request) -> dict[str, Any]:
    clean_provider = provider.strip().lower()
    if clean_provider not in ("gemini", "ollama", "mock"):
        raise HTTPException(status_code=400, detail="Unsupported provider identifier")
    db = request.app.state.db
    settings = request.app.state.settings
    cleared = db.clear_provider_suspension(clean_provider)
    return {
        "ok": True,
        "cleared": cleared,
        "processing": get_effective_processing_state(db, settings),
    }


@api_router.get("/catalog")
def dashboard_model_catalog(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    settings = request.app.state.settings
    counts = db.get_dashboard_counts()["jobs"]
    ledger = TransactionalQuotaLedger(db, settings)
    selector = ModelSelector(db, settings, ledger)
    snap = selector.build_catalog_status_snapshot()
    snap["deferred_jobs_count"] = int(counts.get("deferred", 0))
    snap["retry_wait_jobs_count"] = int(counts.get("retry_wait", 0))
    return snap


@api_router.get("/recovery/dry-run")
def dashboard_recovery_dry_run(request: Request) -> dict[str, Any]:
    db = request.app.state.db
    return db.get_recovery_dry_run_report()
