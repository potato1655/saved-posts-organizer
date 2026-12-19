"""Post capture, listing, updating, and re-analysis endpoints."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit
from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse

from app.budget import get_budget_status
from app.containment import evaluate_analysis_dispatch
from app.db import AnalysisOwnershipConflictError, utc_now_iso
from app.logging_setup import get_stage_logger
from app.models import (
    ConfirmMoveRequest,
    PostCaptureRequest,
    PostPrivacyUpdateRequest,
    PostResponse,
    PostUpdateRequest,
)
from app.pipeline.progress import build_initial_progress

router = APIRouter(prefix="/posts", tags=["posts"])


def _to_post_response(post: dict[str, Any]) -> PostResponse:
    return PostResponse(
        id=post["id"],
        url=post["url"],
        platform=post["platform"],
        shortcode=post.get("shortcode"),
        author=post.get("author"),
        caption=post.get("caption"),
        hashtags=post.get("hashtags", []),
        posted_at=post.get("posted_at"),
        top_comments=post.get("top_comments", []),
        media_urls=post.get("media_urls", []),
        media_type=post.get("media_type", "unknown"),
        media_paths=post.get("media_paths", []),
        extracted_text=post.get("extracted_text"),
        ocr_text=post.get("ocr_text"),
        transcript=post.get("transcript"),
        audio_classification=post.get("audio_classification"),
        visual_descriptions=post.get("visual_descriptions", []),
        ai_summary=post.get("ai_summary"),
        about=post.get("about"),
        tags=post.get("tags", []),
        content_type=post.get("content_type"),
        why_saved=post.get("why_saved"),
        claims=post.get("claims", []),
        fact_check_results=post.get("fact_check_results", []),
        fact_check_status=post.get("fact_check_status", "not_applicable"),
        signals_mismatch=bool(post.get("signals_mismatch", False)),
        signals_mismatch_reason=post.get("signals_mismatch_reason"),
        confidence=post.get("confidence"),
        suggested_collection=post.get("suggested_collection"),
        user_note=post.get("user_note"),
        user_reason=post.get("user_reason"),
        user_tags=post.get("user_tags", []),
        final_collection=post.get("final_collection"),
        move_confirmed=bool(post.get("move_confirmed", False)),
        moved_at=post.get("moved_at"),
        status=post.get("status", "pending_analysis"),
        last_error=post.get("last_error"),
        reanalysis_in_progress=bool(post.get("reanalysis_in_progress", False)),
        reanalysis_last_error=post.get("reanalysis_last_error"),
        previous_analysis=post.get("previous_analysis"),
        edit_revision=int(post.get("edit_revision", 0) or 0),
        evidence_revision=int(post.get("evidence_revision", 1) or 1),
        analysis_evidence_revision=int(post.get("analysis_evidence_revision", 0) or 0),
        analysis_stale=bool(post.get("analysis_stale", False)),
        evidence_changed=bool(post.get("evidence_changed", False)),
        privacy_is_private=bool(post.get("privacy_is_private", False)),
        privacy_sensitive_media=bool(post.get("privacy_sensitive_media", False)),
        privacy_revision=int(post.get("privacy_revision", 1) or 1),
        unavailable_layers=post.get("unavailable_layers", []),
        analysis_progress=post.get("analysis_progress"),
        created_at=post["created_at"],
        updated_at=post["updated_at"],
        analyzed_at=post.get("analyzed_at"),
        correction_history=post.get("correction_history", []),
    )


@router.post("/capture", response_model=PostResponse, status_code=201)
def capture_post(payload: PostCaptureRequest, request: Request) -> PostResponse:
    """Stores raw post immediately before any analysis, then enqueues analysis job."""
    filtered_media: list[Any] = []
    unsupported_media: list[dict[str, Any]] = list(payload.unsupported_media)

    for item in payload.media_urls:
        raw_u = item if isinstance(item, str) else item.url if hasattr(item, "url") else str(item.get("url") or "")
        item_kind = "unknown" if isinstance(item, str) else (item.kind if hasattr(item, "kind") else str(item.get("kind") or "unknown"))
        scheme = urlsplit(raw_u.strip()).scheme.lower()
        if scheme in ("http", "https"):
            filtered_media.append(item)
        elif scheme in ("blob", "data"):
            # Browser-only inline/MSE URLs (e.g. Instagram Reel blob: streams) cannot be fetched
            # by Python, so strip them from downloadable media_urls while preserving the post capture.
            unsupported_media.append({"kind": item_kind, "scheme": scheme})
        else:
            raise HTTPException(
                status_code=422,
                detail=f"Only http/https media URLs are accepted via API (rejected scheme: {scheme or 'local_path'}).",
            )

    if unsupported_media or len(filtered_media) != len(payload.media_urls):
        merged_raw = dict(payload.raw_captured or {})
        existing_unsupported = list(merged_raw.get("unsupported_media") or [])
        for entry in unsupported_media:
            if entry not in existing_unsupported:
                existing_unsupported.append(entry)
        merged_raw["unsupported_media"] = existing_unsupported
        payload = payload.model_copy(
            update={
                "media_urls": filtered_media,
                "unsupported_media": existing_unsupported,
                "raw_captured": merged_raw,
            }
        )

    db = request.app.state.db
    settings = request.app.state.settings
    post, is_new = db.upsert_captured_post(payload)
    log = get_stage_logger("capture", post_id=post["id"])
    log.info(
        "Captured raw post",
        extra={"url": post["url"], "is_new": is_new, "source": payload.source, "media_type": post["media_type"]},
    )

    if is_new or post["status"] in ("pending_analysis", "failed"):
        db.enqueue_job(post["id"], job_type="full_analysis", max_attempts=settings.queue_max_retries)
    elif post.get("evidence_changed"):
        db.enqueue_job(post["id"], job_type="reanalyze", max_attempts=settings.queue_max_retries)
    elif payload.caption and not post.get("ai_summary"):
        db.enqueue_job(post["id"], job_type="full_analysis", max_attempts=settings.queue_max_retries)

    refreshed = db.get_post(post["id"]) or post
    refreshed["evidence_changed"] = bool(post.get("evidence_changed", False))
    return _to_post_response(refreshed)


@router.get("", response_model=list[PostResponse])
def list_posts(
    request: Request,
    status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[PostResponse]:
    db = request.app.state.db
    posts = db.list_posts(status=status, limit=limit, offset=offset)
    return [_to_post_response(p) for p in posts]


@router.get("/by-url", response_model=PostResponse)
def get_post_by_url(request: Request, url: str = Query(..., min_length=1)) -> PostResponse:
    db = request.app.state.db
    post = db.get_post_by_url(url)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    return _to_post_response(post)


@router.get("/{post_id}", response_model=PostResponse)
def get_post(post_id: str, request: Request) -> PostResponse:
    db = request.app.state.db
    post = db.get_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    return _to_post_response(post)


@router.patch("/{post_id}", response_model=PostResponse)
def update_post(post_id: str, payload: PostUpdateRequest, request: Request) -> PostResponse:
    """Saves user note, reason, tags, and final collection, recording versioned correction history."""
    db = request.app.state.db
    settings = request.app.state.settings
    existing = db.get_post(post_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Post not found")

    previous_snapshot = {
        "user_note": existing.get("user_note"),
        "user_reason": existing.get("user_reason"),
        "user_tags": existing.get("user_tags", []),
        "final_collection": existing.get("final_collection"),
        "suggested_collection": existing.get("suggested_collection"),
        "why_saved": existing.get("why_saved"),
        "tags": existing.get("tags", []),
    }

    updates: dict[str, Any] = {}
    if payload.user_note is not None:
        updates["user_note"] = payload.user_note
    if payload.user_reason is not None:
        updates["user_reason"] = payload.user_reason
    if payload.user_tags is not None:
        updates["user_tags"] = payload.user_tags
    if payload.final_collection is not None:
        clean_col = payload.final_collection.strip()
        updates["final_collection"] = clean_col or None
        if clean_col:
            db.ensure_collection(clean_col, is_existing_instagram=False)

    updated_post = db.update_post_fields(post_id, updates, increment_edit_revision=bool(updates)) or existing

    if payload.is_private is not None or payload.sensitive_media is not None:
        try:
            updated_post = (
                db.update_post_privacy(
                    post_id,
                    is_private=payload.is_private,
                    sensitive_media=payload.sensitive_media,
                    confirmed_by_user=payload.confirm_privacy_relaxation,
                )
                or updated_post
            )
        except PermissionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if updates:
        updated_snapshot = {
            "user_note": updated_post.get("user_note"),
            "user_reason": updated_post.get("user_reason"),
            "user_tags": updated_post.get("user_tags", []),
            "final_collection": updated_post.get("final_collection"),
            "suggested_collection": updated_post.get("suggested_collection"),
            "why_saved": updated_post.get("why_saved"),
            "tags": updated_post.get("tags", []),
        }
        db.add_correction_history(
            post_id=post_id,
            previous=previous_snapshot,
            updated=updated_snapshot,
            user_note=updated_post.get("user_note"),
            user_reason=updated_post.get("user_reason"),
            user_tags=updated_post.get("user_tags", []),
            final_collection=updated_post.get("final_collection"),
        )

    if payload.reanalyze:
        try:
            db.enqueue_reanalysis_safely(
                post_id,
                job_type="reanalyze",
                max_attempts=settings.queue_max_retries,
                progress=build_initial_progress(
                    captured_at=existing.get("created_at"),
                    capture_detail="Post queued for re-analysis.",
                ),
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

    refreshed = db.get_post(post_id) or updated_post
    return _to_post_response(refreshed)


@router.post("/{post_id}/privacy", response_model=PostResponse)
def update_post_privacy_endpoint(post_id: str, payload: PostPrivacyUpdateRequest, request: Request) -> PostResponse:
    """Explicit authenticated endpoint to tighten or intentionally relax per-post privacy controls."""
    db = request.app.state.db
    settings = request.app.state.settings
    existing = db.get_post(post_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Post not found")

    try:
        updated = db.update_post_privacy(
            post_id,
            is_private=payload.is_private,
            sensitive_media=payload.sensitive_media,
            confirmed_by_user=payload.confirm_privacy_relaxation,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if payload.reanalyze:
        try:
            db.enqueue_reanalysis_safely(
                post_id,
                job_type="reanalyze",
                max_attempts=settings.queue_max_retries,
                progress=build_initial_progress(
                    captured_at=existing.get("created_at"),
                    capture_detail="Post queued for re-analysis after privacy update.",
                ),
            )
        except AnalysisOwnershipConflictError:
            pass

    refreshed = db.get_post(post_id) or updated or existing
    return _to_post_response(refreshed)


@router.post("/{post_id}/reanalyze", response_model=PostResponse)
def reanalyze_post(post_id: str, request: Request, response: Response) -> Any:
    db = request.app.state.db
    settings = request.app.state.settings
    existing = db.get_post(post_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Post not found")

    try:
        db.enqueue_reanalysis_safely(
            post_id,
            job_type="reanalyze",
            max_attempts=settings.queue_max_retries,
            progress=build_initial_progress(
                captured_at=existing.get("created_at"),
                capture_detail="Post queued for re-analysis.",
            ),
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
    response.headers["X-Analysis-Dispatch-State"] = str(processing["state"])
    response.headers["X-Analysis-Dispatch-Allowed"] = "true" if processing["dispatch_allowed"] else "false"
    refreshed = db.get_post(post_id) or existing
    return _to_post_response(refreshed)


@router.post("/{post_id}/confirm-move", response_model=PostResponse)
def confirm_move(post_id: str, payload: ConfirmMoveRequest, request: Request) -> PostResponse:
    """
    Confirms moving a post to a collection ONLY when explicitly confirmed by the user.
    Enforces the daily move cap.
    """
    if not payload.confirmed_by_user:
        raise HTTPException(status_code=400, detail="Explicit user confirmation (confirmed_by_user=true) is required.")

    db = request.app.state.db
    settings = request.app.state.settings
    existing = db.get_post(post_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Post not found")

    budget = get_budget_status(db, settings)
    if not budget.move_cap_remaining:
        raise HTTPException(
            status_code=429,
            detail=f"Daily move cap reached ({budget.daily_moves_used}/{budget.daily_move_cap}).",
        )

    clean_col = payload.collection_name.strip()
    if not clean_col:
        raise HTTPException(status_code=400, detail="Collection name cannot be empty.")

    db.ensure_collection(clean_col, is_existing_instagram=False)
    previous_col = existing.get("final_collection") or existing.get("suggested_collection")
    now = utc_now_iso()
    updated = db.update_post_fields(
        post_id,
        {
            "final_collection": clean_col,
            "move_confirmed": True,
            "moved_at": now,
        },
        increment_edit_revision=True,
    )
    db.record_usage("extension", "confirm-move", tokens_used=0, requests_count=1, action_type="move_post", post_id=post_id)

    if previous_col != clean_col:
        db.add_correction_history(
            post_id=post_id,
            previous={"final_collection": existing.get("final_collection"), "suggested_collection": existing.get("suggested_collection")},
            updated={"final_collection": clean_col, "move_confirmed": True},
            user_note=existing.get("user_note"),
            user_reason=existing.get("user_reason"),
            user_tags=existing.get("user_tags", []),
            final_collection=clean_col,
        )

    log = get_stage_logger("confirm_move", post_id=post_id)
    log.info("Confirmed collection move", extra={"collection": clean_col, "daily_moves": budget.daily_moves_used + 1})
    refreshed = db.get_post(post_id) or updated or existing
    return _to_post_response(refreshed)
