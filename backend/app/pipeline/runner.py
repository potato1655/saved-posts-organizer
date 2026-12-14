"""End-to-end analysis pipeline runner with debug artifact saving."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from app.config import Settings
from app.db import Database, utc_now_iso
from app.logging_setup import get_stage_logger
from app.pipeline.audio import analyze_post_audio
from app.pipeline.collections import choose_collection
from app.pipeline.embeddings import find_similar_posts, update_post_embedding
from app.pipeline.factcheck import run_fact_check_pass
from app.pipeline.media import prepare_post_media
from app.pipeline.ocr import extract_ocr_from_images
from app.pipeline.reconcile import describe_visuals, reconcile_post_signals
from app.providers.base import sanitize_error_message
from app.providers.router import ProviderRouter


def _write_debug_artifacts(settings: Settings, post_id: str, artifacts: dict[str, Any]) -> None:
    if not settings.debug_mode:
        return
    out_dir = settings.resolve_path(settings.debug_output_dir) / post_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in artifacts.items():
        target = out_dir / filename
        if isinstance(content, str):
            target.write_text(content, encoding="utf-8")
        else:
            target.write_text(json.dumps(content, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def run_post_analysis(
    db: Database,
    settings: Settings,
    router: ProviderRouter,
    post_id: str,
    *,
    ocr_fn: Callable[[Path], str] | None = None,
    transcribe_fn: Callable[[Path], str] | None = None,
    similar_posts_fn: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
    collection_suggester_fn: Callable[..., tuple[str | None, bool]] | None = None,
    fact_checker_fn: Callable[[dict[str, Any], list[str]], tuple[list[dict[str, Any]], str]] | None = None,
    embedding_updater_fn: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Executes all pipeline layers separately, then reconciles, groups, and fact-checks."""
    log = get_stage_logger("pipeline", post_id=post_id)
    post = db.get_post(post_id)
    if not post:
        raise ValueError(f"Post {post_id} not found")

    db.update_post_fields(post_id, {"status": "analyzing", "last_error": None})
    log.info("Starting analysis pipeline", extra={"media_type": post.get("media_type"), "url": post.get("url")})

    try:
        return _run_pipeline_stages(
            db,
            settings,
            router,
            post,
            ocr_fn=ocr_fn,
            transcribe_fn=transcribe_fn,
            similar_posts_fn=similar_posts_fn,
            collection_suggester_fn=collection_suggester_fn,
            fact_checker_fn=fact_checker_fn,
            embedding_updater_fn=embedding_updater_fn,
            log=log,
        )
    except Exception as exc:
        safe_err = sanitize_error_message(f"{type(exc).__name__}: {exc}", [settings.gemini_api_key, settings.api_token])
        db.update_post_fields(post_id, {"status": "failed", "last_error": safe_err})
        raise


def _run_pipeline_stages(
    db: Database,
    settings: Settings,
    router: ProviderRouter,
    post: dict[str, Any],
    *,
    ocr_fn: Callable[[Path], str] | None = None,
    transcribe_fn: Callable[[Path], str] | None = None,
    similar_posts_fn: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
    collection_suggester_fn: Callable[..., tuple[str | None, bool]] | None = None,
    fact_checker_fn: Callable[[dict[str, Any], list[str]], tuple[list[dict[str, Any]], str]] | None = None,
    embedding_updater_fn: Callable[[dict[str, Any]], None] | None = None,
    log: Any = None,
) -> dict[str, Any]:
    post_id = post["id"]

    # 1. Media download/cache + frame sampling + audio extraction
    trusted_roots = [settings.resolve_path(r) for r in settings.trusted_local_media_roots]
    media_res = prepare_post_media(
        post,
        settings.resolve_path(settings.media_cache_dir),
        min_frames=settings.frame_sample_min,
        max_frames=settings.frame_sample_max,
        timeout_seconds=settings.media_download_timeout_seconds,
        max_download_bytes=settings.media_max_download_bytes,
        max_redirects=settings.media_max_redirects,
        trusted_local_roots=trusted_roots,
        allowed_host_suffixes=settings.media_allowed_host_suffixes,
        local_only_mode=settings.local_only_mode,
    )

    # 2. On-screen text OCR
    ocr_res = extract_ocr_from_images(
        media_res.image_paths,
        post_id=post_id,
        preferred_engine=settings.ocr_engine,
        ocr_fn=ocr_fn,
    )

    # 3. Audio classification + gated faster-whisper speech transcription
    audio_res = analyze_post_audio(
        post,
        media_res.audio_path,
        whisper_model=settings.whisper_model,
        whisper_device=settings.whisper_device,
        local_only_mode=settings.local_only_mode,
        media_unavailable=("audio_classification" in media_res.unavailable_layers),
        transcribe_fn=transcribe_fn,
    )

    # 4. Visual description (images, carousel slides, or sampled frames)
    visual_descriptions = describe_visuals(
        router,
        media_res.image_paths,
        post_id=post_id,
        media_type=post.get("media_type", "unknown"),
    )

    # 5. Similar past posts & user corrections
    similar_posts = (
        similar_posts_fn(post)
        if similar_posts_fn is not None
        else find_similar_posts(db, settings, post, top_k=settings.max_similar_posts)
    )
    existing_collections = [c["name"] for c in db.list_collections()]

    # 6. Reconciliation LLM call across all signals
    reconciled = reconcile_post_signals(
        router,
        settings,
        post,
        ocr_text=ocr_res.combined_text,
        transcript=audio_res.transcript,
        audio_classification=audio_res.classification,
        visual_descriptions=visual_descriptions,
        existing_collections=existing_collections,
        similar_posts=similar_posts,
    )

    # 7. Collection suggestion refinement (prefer existing collections first)
    if collection_suggester_fn is not None:
        suggested_collection, _proposed_new = collection_suggester_fn(
            post=post,
            reconciled=reconciled,
            existing_collections=existing_collections,
            similar_posts=similar_posts,
        )
    else:
        suggested_collection, _proposed_new = choose_collection(
            post=post,
            reconciled=reconciled,
            existing_collections=existing_collections,
            similar_posts=similar_posts,
        )

    # Low confidence -> needs_review
    final_status = "needs_review" if reconciled.confidence < settings.confidence_threshold else "analyzed"

    extracted_combined = "\n\n".join(
        part
        for part in [
            f"Caption: {post.get('caption') or ''}",
            f"OCR: {ocr_res.combined_text}" if ocr_res.combined_text else "",
            f"Transcript ({audio_res.classification}): {audio_res.transcript}" if audio_res.transcript else "",
            (
                f"Unavailable analysis layers (media missing/invalid): {', '.join(media_res.unavailable_layers)}"
                if media_res.unavailable_layers
                else ""
            ),
        ]
        if part
    )

    summary_text = reconciled.summary
    if media_res.unavailable_layers:
        if "thumbnail_only" in media_res.unavailable_layers:
            notice = f"[Thumbnail-only analysis — video unavailable; unavailable layers: {', '.join(media_res.unavailable_layers)}]"
        else:
            notice = f"[Incomplete analysis — unavailable layers: {', '.join(media_res.unavailable_layers)}]"
        if not summary_text.startswith(notice):
            summary_text = f"{notice} {summary_text}".strip()

    # 8. Separate fact-check pass (only when checkable factual claims exist)
    fact_check_results: list[dict[str, Any]] = []
    fact_check_status = "not_applicable"
    if reconciled.claims:
        if fact_checker_fn is not None:
            fact_check_results, fact_check_status = fact_checker_fn(post, reconciled.claims)
        else:
            fact_check_results, fact_check_status = run_fact_check_pass(
                router,
                post,
                reconciled.claims,
                local_only_mode=settings.local_only_mode,
            )

    now = utc_now_iso()
    updated = db.update_post_fields(
        post_id,
        {
            "media_paths": [str(p) for p in media_res.media_paths],
            "extracted_text": extracted_combined,
            "ocr_text": ocr_res.combined_text,
            "transcript": audio_res.transcript,
            "audio_classification": audio_res.classification,
            "visual_descriptions": visual_descriptions,
            "ai_summary": summary_text,
            "about": reconciled.about,
            "tags": reconciled.tags,
            "content_type": reconciled.content_type,
            "why_saved": reconciled.why_saved,
            "claims": reconciled.claims,
            "fact_check_results": fact_check_results,
            "fact_check_status": fact_check_status,
            "signals_mismatch": reconciled.signals_mismatch,
            "signals_mismatch_reason": reconciled.signals_mismatch_reason,
            "confidence": reconciled.confidence,
            "suggested_collection": suggested_collection,
            "status": final_status,
            "unavailable_layers": media_res.unavailable_layers,
            "analyzed_at": now,
            "last_error": None,
        },
    )

    if updated:
        if embedding_updater_fn is not None:
            embedding_updater_fn(updated)
        else:
            update_post_embedding(db, settings, updated)
        updated = db.get_post(post_id) or updated

    _write_debug_artifacts(
        settings,
        post_id,
        {
            "frames.json": {
                "media_paths": [str(p) for p in media_res.media_paths],
                "image_paths": [str(p) for p in media_res.image_paths],
                "video_duration_seconds": media_res.video_duration_seconds,
                "frame_timestamps": media_res.frame_timestamps,
                "audio_path": str(media_res.audio_path) if media_res.audio_path else None,
                "unavailable_layers": media_res.unavailable_layers,
            },
            "ocr.txt": ocr_res.combined_text,
            "ocr_per_image.json": ocr_res.per_image,
            "audio.json": {
                "classification": audio_res.classification,
                "speech_ratio": audio_res.speech_ratio,
                "reason": audio_res.reason,
                "transcript": audio_res.transcript,
            },
            "transcript.txt": audio_res.transcript,
            "visual_descriptions.json": visual_descriptions,
            "reconcile_raw.json": reconciled.raw_json,
            "pipeline_trace.json": {
                "post_id": post_id,
                "status": final_status,
                "confidence": reconciled.confidence,
                "signals_mismatch": reconciled.signals_mismatch,
                "suggested_collection": suggested_collection,
                "fact_check_status": fact_check_status,
                "unavailable_layers": media_res.unavailable_layers,
                "analyzed_at": now,
            },
        },
    )

    log.info(
        "Analysis pipeline completed",
        extra={
            "status": final_status,
            "confidence": reconciled.confidence,
            "signals_mismatch": reconciled.signals_mismatch,
            "claims_count": len(reconciled.claims),
        },
    )
    return updated or post
