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
from app.pipeline.progress import PipelineProgressTracker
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
    tracker = PipelineProgressTracker(db, post_id, captured_at=post.get("created_at"))

    try:
        return _run_pipeline_stages(
            db,
            settings,
            router,
            post,
            tracker=tracker,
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
        tracker.fail_active_stage(safe_err)
        db.update_post_fields(post_id, {"status": "failed", "last_error": safe_err})
        raise


def _run_pipeline_stages(
    db: Database,
    settings: Settings,
    router: ProviderRouter,
    post: dict[str, Any],
    *,
    tracker: PipelineProgressTracker,
    ocr_fn: Callable[[Path], str] | None = None,
    transcribe_fn: Callable[[Path], str] | None = None,
    similar_posts_fn: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
    collection_suggester_fn: Callable[..., tuple[str | None, bool]] | None = None,
    fact_checker_fn: Callable[[dict[str, Any], list[str]], tuple[list[dict[str, Any]], str]] | None = None,
    embedding_updater_fn: Callable[[dict[str, Any]], None] | None = None,
    log: Any = None,
) -> dict[str, Any]:
    post_id = post["id"]

    # 2. Media download/cache + frame sampling + audio extraction
    tracker.start_stage("media", "Retrieving and validating media assets...")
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
    unavail_set = set(media_res.unavailable_layers)
    if "thumbnail_only" in unavail_set:
        tracker.finish_stage("media", "partial", "Thumbnail available; Reel video unavailable.")
    elif "partial_media_extraction" in unavail_set:
        tracker.finish_stage(
            "media",
            "partial",
            f"{len(media_res.media_paths)} media asset(s) ready; {media_res.missing_media_count + media_res.invalid_media_count} unavailable.",
        )
    elif "visual_analysis" in unavail_set:
        tracker.finish_stage("media", "unavailable", "Expected media missing or invalid.")
    elif not media_res.media_paths:
        tracker.finish_stage("media", "skipped", "Text-only post; no media URLs.")
    elif media_res.video_paths:
        tracker.finish_stage(
            "media",
            "completed",
            f"{len(media_res.video_paths)} video(s), {len(media_res.image_paths)} frame(s) extracted.",
        )
    else:
        tracker.finish_stage("media", "completed", f"{len(media_res.media_paths)} image asset(s) cached.")

    # 3. On-screen text OCR
    tracker.start_stage("ocr", "Extracting on-screen text...")
    ocr_res = extract_ocr_from_images(
        media_res.image_paths,
        post_id=post_id,
        preferred_engine=settings.ocr_engine,
        ocr_fn=ocr_fn,
    )
    if "ocr" in unavail_set:
        tracker.finish_stage("ocr", "unavailable", "Skipped because visual media is unavailable.")
    elif not media_res.image_paths:
        tracker.finish_stage("ocr", "skipped", "No images or frames available for OCR.")
    elif ocr_res.engine_used == "none":
        tracker.finish_stage("ocr", "unavailable", "No OCR engine available.")
    elif ocr_res.combined_text:
        tracker.finish_stage("ocr", "completed", f"Text extracted from {len(ocr_res.per_image)} image(s) via {ocr_res.engine_used}.")
    else:
        tracker.finish_stage("ocr", "completed", f"OCR completed across {len(ocr_res.per_image)} image(s); no text found.")

    # 4. Audio classification + gated faster-whisper speech transcription
    tracker.start_stage("audio", "Classifying audio and transcribing speech...")
    audio_res = analyze_post_audio(
        post,
        media_res.audio_path,
        whisper_model=settings.whisper_model,
        whisper_device=settings.whisper_device,
        local_only_mode=settings.local_only_mode,
        media_unavailable=("audio_classification" in unavail_set),
        transcribe_fn=transcribe_fn,
    )
    if "audio_classification" in unavail_set or audio_res.classification == "unavailable":
        tracker.finish_stage("audio", "unavailable", "Video/audio media unavailable.")
    elif audio_res.classification == "none":
        tracker.finish_stage("audio", "skipped", "No audio stream present.")
    elif audio_res.classification == "silence":
        tracker.finish_stage("audio", "completed", "Audio classified as silence; transcription skipped.")
    elif audio_res.classification == "background_music":
        tracker.finish_stage("audio", "completed", "Audio classified as background_music; lyrics excluded.")
    elif audio_res.transcript:
        tracker.finish_stage(
            "audio",
            "completed",
            f"Classified as {audio_res.classification}; transcribed ({len(audio_res.transcript)} chars).",
        )
    else:
        tracker.finish_stage("audio", "partial", f"Classified as {audio_res.classification}; no transcript produced.")

    # 5. Visual description (images, carousel slides, or sampled frames)
    tracker.start_stage("vision", "Describing visual content...")
    visual_descriptions = describe_visuals(
        router,
        media_res.image_paths,
        post_id=post_id,
        media_type=post.get("media_type", "unknown"),
    )
    if "visual_analysis" in unavail_set:
        tracker.finish_stage("vision", "unavailable", "Visual analysis unavailable (missing/invalid media).")
    elif not media_res.image_paths:
        tracker.finish_stage("vision", "skipped", "No visual assets to describe.")
    elif "thumbnail_only" in unavail_set:
        tracker.finish_stage("vision", "partial", "Thumbnail described; Reel video frames unavailable.")
    else:
        tracker.finish_stage("vision", "completed", f"Described {len(media_res.image_paths)} image/frame(s).")

    # 6. Similar past posts & user corrections
    tracker.start_stage("similar_posts", "Retrieving similar past posts and corrections...")
    similar_posts = (
        similar_posts_fn(post)
        if similar_posts_fn is not None
        else find_similar_posts(db, settings, post, top_k=settings.max_similar_posts)
    )
    existing_collections = [c["name"] for c in db.list_collections()]
    tracker.finish_stage(
        "similar_posts",
        "completed",
        f"Retrieved {len(similar_posts)} similar past post(s)." if similar_posts else "No similar analyzed posts yet.",
    )

    # 7. Reconciliation LLM call across all signals
    tracker.start_stage("reconcile", "Reconciling signals with AI model...")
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
    tracker.finish_stage(
        "reconcile",
        "completed",
        f"Type '{reconciled.content_type}', confidence {reconciled.confidence:.2f}"
        + (" (needs review)" if reconciled.confidence < settings.confidence_threshold else "")
        + (" [signals mismatch]" if reconciled.signals_mismatch else ""),
    )

    # 8. Collection suggestion refinement (prefer existing collections first)
    tracker.start_stage("collection", "Evaluating collection recommendation...")
    if collection_suggester_fn is not None:
        suggested_collection, proposed_new = collection_suggester_fn(
            post=post,
            reconciled=reconciled,
            existing_collections=existing_collections,
            similar_posts=similar_posts,
        )
    else:
        suggested_collection, proposed_new = choose_collection(
            post=post,
            reconciled=reconciled,
            existing_collections=existing_collections,
            similar_posts=similar_posts,
        )
    tracker.finish_stage(
        "collection",
        "completed",
        f"Suggested '{suggested_collection or 'None'}'"
        + (" (new collection proposed)" if proposed_new else " (matched existing collection)"),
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

    # 9. Separate fact-check pass (only when checkable factual claims exist)
    tracker.start_stage("factcheck", "Checking extracted factual claims...")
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
    if not reconciled.claims:
        tracker.finish_stage("factcheck", "skipped", "No factual claims were extracted.")
    elif fact_check_status == "skipped_local_only":
        tracker.finish_stage("factcheck", "skipped", "Fact-check skipped because LOCAL_ONLY_MODE is enabled.")
    elif fact_check_status == "not_applicable":
        tracker.finish_stage("factcheck", "skipped", "Extracted statements were opinions, not checkable claims.")
    elif fact_check_status == "error":
        tracker.finish_stage("factcheck", "failed", "Fact-check evaluation failed.")
    else:
        tracker.finish_stage("factcheck", "completed", f"Checked {len(fact_check_results)} claim(s).")

    # 10. Final persistence & embedding index update
    tracker.start_stage("finalize", "Saving final analysis and updating similarity index...")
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
        tracker.finish_stage("finalize", "completed", f"Saved '{final_status}' result and updated embedding.")
        final_progress = tracker.complete_pipeline(final_status)
        updated = db.get_post(post_id) or updated
    else:
        tracker.finish_stage("finalize", "completed", f"Saved '{final_status}' result.")
        final_progress = tracker.complete_pipeline(final_status)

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
                "analysis_progress": final_progress,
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
