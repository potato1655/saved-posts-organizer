"""End-to-end analysis pipeline runner with debug artifact saving."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any, Callable
import uuid

from app.config import Settings
from app.containment import AnalysisDispatchBlockedError, ensure_analysis_dispatch_allowed
from app.db import AnalysisOwnershipConflictError, Database, JobLeaseContext, StaleLeaseError, utc_now_iso
from app.logging_setup import get_stage_logger
from app.pipeline.audio import AudioAnalysisResult, analyze_post_audio
from app.pipeline.checkpoints import (
    STAGE_ALGORITHM_VERSIONS,
    active_llm_descriptor,
    fingerprint_data,
    hash_paths,
    normalize_media_urls_for_fingerprint,
    select_reusable_checkpoint,
)
from app.pipeline.collections import choose_collection
from app.pipeline.embeddings import find_similar_posts, update_post_embedding
from app.pipeline.factcheck import evaluate_fact_check_pass, run_fact_check_pass
from app.privacy import (
    DependencyPrivacyRevokedError,
    PrivacyRevokedMidRunError,
    StaleEvidenceMidRunError,
    build_similar_post_dependencies,
    classify_post_privacy,
    ensure_outbound_dispatch_authorized,
    is_media_cloud_restricted,
    prepare_reconciliation_inputs,
    resolve_outbound_privacy_policy,
    resolve_target_is_external_cloud,
    validate_similar_post_dependencies,
)
from app.pipeline.media import (
    MediaExtractionResult,
    _safe_post_cache_dir,
    cache_media_items,
    compute_unavailable_layers_for_media,
    extract_video_frames_and_audio,
    validate_cached_media_file,
)
from app.pipeline.ocr import OCRResult, extract_ocr_from_images
from app.pipeline.progress import PipelineProgressTracker
from app.pipeline.reconcile import ReconciledAnalysis, describe_visuals, reconcile_post_signals
from app.providers.base import classify_provider_failure, sanitize_error_message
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


def start_lease_heartbeat(
    db: Database,
    lease: JobLeaseContext,
    *,
    lease_seconds: int = 300,
) -> tuple[threading.Event, threading.Thread]:
    """Starts a daemon heartbeat thread renewing lease ownership until stop_event is set."""
    stop_event = threading.Event()

    def _heartbeat_loop() -> None:
        interval = max(10.0, float(lease_seconds) / 3.0)
        while not stop_event.wait(interval):
            try:
                if not db.renew_job_lease(
                    lease.job_id,
                    lease.worker_id,
                    lease_seconds=lease_seconds,
                    claim_token=lease.claim_token,
                    claim_generation=lease.claim_generation,
                ):
                    break
            except Exception:
                break

    hb_thread = threading.Thread(target=_heartbeat_loop, name=f"lease-hb-{lease.job_id}", daemon=True)
    hb_thread.start()
    return stop_event, hb_thread


def _assert_lease_if_bound(db: Database, job_lease: JobLeaseContext | None, post_id: str) -> None:
    if job_lease is not None and not db.is_job_lease_valid(job_lease):
        raise StaleLeaseError(f"Job lease ownership lost before stage execution for post {post_id}")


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
    force_full_reanalysis: bool = False,
    job_lease: JobLeaseContext | None = None,
    direct_job_type: str = "reanalyze",
) -> dict[str, Any]:
    """Executes all pipeline layers separately with per-post ownership fencing and stage checkpoints."""
    log = get_stage_logger("pipeline", post_id=post_id)
    ensure_analysis_dispatch_allowed(db, settings, operation="pipeline_execution")

    owned_lease: JobLeaseContext | None = None
    if job_lease is None:
        owned_lease = db.acquire_direct_job_lease(
            post_id,
            worker_id=f"direct-{os.getpid()}-{uuid.uuid4().hex[:6]}",
            job_type=direct_job_type,
            lease_seconds=300,
            max_attempts=settings.queue_max_retries,
        )
        active_lease = owned_lease
    else:
        active_lease = job_lease
        _assert_lease_if_bound(db, active_lease, post_id)

    hb_stop: threading.Event | None = None
    hb_thread: threading.Thread | None = None
    if owned_lease is not None:
        hb_stop, hb_thread = start_lease_heartbeat(db, owned_lease, lease_seconds=300)

    try:
        ensure_analysis_dispatch_allowed(db, settings, operation="pipeline_execution")
        post = db.get_post(post_id)
        if not post:
            raise ValueError(f"Post {post_id} not found")

        expected_edit_revision = int(post.get("edit_revision") or 0)
        expected_evidence_revision = int(post.get("evidence_revision") or 1)
        expected_privacy_revision = int(post.get("privacy_revision") or 1)
        has_prior = bool(post.get("previous_analysis")) or (
            post.get("status") in ("analyzed", "needs_review")
            and bool(post.get("ai_summary"))
            and bool(post.get("analyzed_at"))
        )
        if has_prior and not post.get("reanalysis_in_progress"):
            post = db.begin_reanalysis_snapshot(post_id, job_lease=active_lease) or post
        elif not has_prior:
            db.update_post_fields(post_id, {"status": "analyzing", "last_error": None}, job_lease=active_lease)

        log.info(
            "Starting analysis pipeline",
            extra={
                "media_type": post.get("media_type"),
                "url": post.get("url"),
                "force_full": force_full_reanalysis,
                "reanalysis": has_prior,
            },
        )
        tracker = PipelineProgressTracker(db, post_id, captured_at=post.get("created_at"), job_lease=active_lease)

        try:
            result = _run_pipeline_stages(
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
                force_full_reanalysis=force_full_reanalysis,
                expected_edit_revision=expected_edit_revision,
                expected_evidence_revision=expected_evidence_revision,
                expected_privacy_revision=expected_privacy_revision,
                job_lease=active_lease,
                log=log,
            )
            if owned_lease is not None:
                committed = db.complete_job(
                    owned_lease.job_id,
                    claim_token=owned_lease.claim_token,
                    claim_generation=owned_lease.claim_generation,
                )
                if not committed:
                    raise StaleLeaseError(f"Lost lease ownership before direct completion for post {post_id}")
            return result
        except PrivacyRevokedMidRunError as exc:
            log.warning(
                "Aborted analysis run immediately after mid-run privacy restriction change",
                extra={"reason": exc.reason, "operation": exc.operation},
            )
            try:
                tracker.fail_active_stage(f"Withheld by privacy restriction ({exc.reason}).")
                final_prog = tracker.complete_pipeline("needs_review")
                revoked_post = db.record_privacy_revoked_state(
                    post_id,
                    reason=exc.reason,
                    unavailable_layers=[exc.reason],
                    progress=final_prog,
                    job_lease=active_lease,
                )
            except StaleLeaseError:
                raise
            if owned_lease is not None:
                committed = db.complete_job(
                    owned_lease.job_id,
                    claim_token=owned_lease.claim_token,
                    claim_generation=owned_lease.claim_generation,
                )
                if not committed:
                    raise StaleLeaseError(f"Lost lease ownership before privacy completion for post {post_id}")
            return revoked_post or db.get_post(post_id) or post
        except StaleLeaseError:
            log.warning("Stopping stale worker cooperatively after lease loss")
            raise
        except StaleEvidenceMidRunError as exc:
            log.warning(
                "Aborted analysis run after mid-run material evidence change",
                extra={"reason": exc.reason, "operation": exc.operation},
            )
            try:
                tracker.fail_active_stage("Material evidence changed mid-run; aborted stale dispatch.")
                final_prog = tracker.complete_pipeline("stale_refresh_needed")
                aborted_post = db.record_stale_evidence_abort(
                    post_id,
                    expected_evidence_revision=expected_evidence_revision,
                    progress=final_prog,
                    job_lease=active_lease,
                )
            except StaleLeaseError:
                raise
            if owned_lease is not None:
                committed = db.complete_job(
                    owned_lease.job_id,
                    claim_token=owned_lease.claim_token,
                    claim_generation=owned_lease.claim_generation,
                )
                if not committed:
                    raise StaleLeaseError(f"Lost lease ownership before stale-evidence abort completion for post {post_id}")
            return aborted_post or db.get_post(post_id) or post
        except AnalysisDispatchBlockedError as exc:
            safe_err = sanitize_error_message(f"{type(exc).__name__}: {exc}", [settings.gemini_api_key, settings.api_token])
            try:
                tracker.fail_active_stage(safe_err)
                db.preserve_previous_analysis_on_failure(post_id, safe_err, final_failure=False, job_lease=active_lease)
            except StaleLeaseError:
                pass
            if owned_lease is not None:
                retry_after = float(exc.retry_after) if exc.retry_after is not None else 60.0
                next_run = (datetime.now(timezone.utc) + timedelta(seconds=retry_after)).isoformat()
                db.reschedule_job(
                    owned_lease.job_id,
                    next_run,
                    safe_err,
                    is_quota_deferral=True,
                    error_category=exc.error_category or exc.state,
                    claim_token=owned_lease.claim_token,
                    claim_generation=owned_lease.claim_generation,
                )
            raise
        except Exception as exc:
            safe_err = sanitize_error_message(f"{type(exc).__name__}: {exc}", [settings.gemini_api_key, settings.api_token])
            try:
                tracker.fail_active_stage(safe_err)
                db.preserve_previous_analysis_on_failure(post_id, safe_err, final_failure=True, job_lease=active_lease)
            except StaleLeaseError:
                pass
            if owned_lease is not None:
                failure = classify_provider_failure(exc)
                is_q = bool(failure["is_quota_deferral"])
                delay = float(failure["retry_after_seconds"] or 60.0) if is_q else 0.0
                next_run = (datetime.now(timezone.utc) + timedelta(seconds=delay)).isoformat()
                db.reschedule_job(
                    owned_lease.job_id,
                    next_run,
                    safe_err,
                    failed_permanently=not is_q,
                    is_quota_deferral=is_q,
                    error_category=str(failure["category"]),
                    claim_token=owned_lease.claim_token,
                    claim_generation=owned_lease.claim_generation,
                )
            raise
    except AnalysisDispatchBlockedError as exc:
        if owned_lease is not None:
            safe_err = sanitize_error_message(f"{type(exc).__name__}: {exc}", [settings.gemini_api_key, settings.api_token])
            retry_after = float(exc.retry_after) if exc.retry_after is not None else 60.0
            next_run = (datetime.now(timezone.utc) + timedelta(seconds=retry_after)).isoformat()
            db.reschedule_job(
                owned_lease.job_id,
                next_run,
                safe_err,
                is_quota_deferral=True,
                error_category=exc.error_category or exc.state,
                claim_token=owned_lease.claim_token,
                claim_generation=owned_lease.claim_generation,
            )
        raise
    finally:
        if hb_stop is not None:
            hb_stop.set()
        if hb_thread is not None:
            hb_thread.join(timeout=1.0)


def run_post_analysis_batch(
    db: Database,
    settings: Settings,
    router: ProviderRouter,
    post_ids: list[str],
    *,
    job_type: str = "fixture_analysis",
) -> list[dict[str, Any]]:
    """Atomically claims fenced leases for every post in the batch before executing any provider work."""
    ensure_analysis_dispatch_allowed(db, settings, operation=job_type)
    if not post_ids:
        return []
    leases = db.acquire_direct_job_leases_batch(
        post_ids,
        worker_id=f"batch-{os.getpid()}-{uuid.uuid4().hex[:6]}",
        job_type=job_type,
        lease_seconds=300,
        max_attempts=settings.queue_max_retries,
    )
    results: list[dict[str, Any]] = []
    for idx, (pid, lease) in enumerate(zip(post_ids, leases)):
        hb_stop, hb_thread = start_lease_heartbeat(db, lease, lease_seconds=300)
        try:
            res = run_post_analysis(db, settings, router, pid, job_lease=lease)
            committed = db.complete_job(
                lease.job_id,
                claim_token=lease.claim_token,
                claim_generation=lease.claim_generation,
            )
            if not committed:
                raise StaleLeaseError(f"Lost lease ownership completing batch job for post {pid}")
            results.append(res)
        except StaleLeaseError:
            db.release_unstarted_direct_leases(leases[idx + 1 :])
            raise
        except AnalysisDispatchBlockedError as exc:
            safe_err = sanitize_error_message(f"{type(exc).__name__}: {exc}", [settings.gemini_api_key, settings.api_token])
            retry_after = float(exc.retry_after) if exc.retry_after is not None else 60.0
            next_run = (datetime.now(timezone.utc) + timedelta(seconds=retry_after)).isoformat()
            db.reschedule_job(
                lease.job_id,
                next_run,
                safe_err,
                is_quota_deferral=True,
                error_category=exc.error_category or exc.state,
                claim_token=lease.claim_token,
                claim_generation=lease.claim_generation,
            )
            db.release_unstarted_direct_leases(leases[idx + 1 :])
            raise
        except Exception as exc:
            safe_err = sanitize_error_message(f"{type(exc).__name__}: {exc}", [settings.gemini_api_key, settings.api_token])
            failure = classify_provider_failure(exc)
            is_q = bool(failure["is_quota_deferral"])
            delay = float(failure["retry_after_seconds"] or 60.0) if is_q else 0.0
            next_run = (datetime.now(timezone.utc) + timedelta(seconds=delay)).isoformat()
            db.reschedule_job(
                lease.job_id,
                next_run,
                safe_err,
                failed_permanently=not is_q,
                is_quota_deferral=is_q,
                error_category=str(failure["category"]),
                claim_token=lease.claim_token,
                claim_generation=lease.claim_generation,
            )
            db.release_unstarted_direct_leases(leases[idx + 1 :])
            raise
        finally:
            hb_stop.set()
            hb_thread.join(timeout=1.0)
    return results


def _prepare_media_with_checkpoints(
    db: Database,
    settings: Settings,
    post: dict[str, Any],
    *,
    checkpoints: dict[str, dict[str, Any]],
    force_full_reanalysis: bool,
    job_lease: JobLeaseContext | None = None,
) -> tuple[MediaExtractionResult, bool, bool, bool]:
    """
    Runs or reuses independent checkpoints for:
      1. media_retrieval
      2. video_frames (depends on video digest + frame_sample_min/max)
      3. audio_extraction (depends ONLY on video digest, NOT frame sampling)
    Returns (media_result, mr_reused, vf_reused, ae_reused).
    """
    post_id = post["id"]
    cache_root = settings.resolve_path(settings.media_cache_dir)
    post_dir = _safe_post_cache_dir(cache_root, post_id)
    post_dir.mkdir(parents=True, exist_ok=True)
    media_urls = post.get("media_urls") or []
    raw_captured = post.get("raw_captured") or {}
    unsupported_media = list(post.get("unsupported_media") or raw_captured.get("unsupported_media") or [])

    # 1. media_retrieval checkpoint (normalized signed CDN URLs prevent spurious invalidation)
    mr_in_fp = fingerprint_data(
        {
            "media_urls": normalize_media_urls_for_fingerprint(media_urls),
            "media_type": post.get("media_type"),
            "unsupported_media": unsupported_media,
        }
    )
    mr_cfg_fp = fingerprint_data(
        {
            "local_only_mode": settings.local_only_mode,
            "allowed_host_suffixes": list(settings.media_allowed_host_suffixes),
        }
    )
    mr_cp = select_reusable_checkpoint(
        checkpoints,
        "media_retrieval",
        input_fp=mr_in_fp,
        config_fp=mr_cfg_fp,
        post_dir=post_dir,
        force_reanalysis=force_full_reanalysis,
        validate_media_artifacts=True,
    )
    # Do not reuse an online retrieval checkpoint that had missing transient downloads
    if mr_cp is not None and not settings.local_only_mode:
        if int(mr_cp["output"].get("missing_media_count", 0)) > 0:
            mr_cp = None

    mr_reused = False
    media_paths: list[Path] = []
    video_paths: list[Path] = []
    image_only_paths: list[Path] = []
    counts = {"missing": 0, "invalid": 0}

    if mr_cp is not None:
        mr_out = mr_cp["output"]
        media_items = mr_out.get("media_items") or []
        for entry in media_items:
            p = Path(entry["path"])
            kind = entry.get("kind", "image")
            media_paths.append(p)
            if kind == "video":
                video_paths.append(p)
            else:
                image_only_paths.append(p)
        counts["missing"] = int(mr_out.get("missing_media_count", 0))
        counts["invalid"] = int(mr_out.get("invalid_media_count", 0))
        mr_reused = True
    else:
        trusted_roots = [settings.resolve_path(r) for r in settings.trusted_local_media_roots]
        cached = cache_media_items(
            post_id,
            media_urls,
            cache_root,
            timeout_seconds=settings.media_download_timeout_seconds,
            max_download_bytes=settings.media_max_download_bytes,
            max_redirects=settings.media_max_redirects,
            trusted_local_roots=trusted_roots,
            allowed_host_suffixes=settings.media_allowed_host_suffixes,
            local_only_mode=settings.local_only_mode,
            status_out=counts,
            asset_db=db,
        )
        media_items_meta: list[dict[str, Any]] = []
        for p, kind in cached:
            media_paths.append(p)
            if kind == "video":
                video_paths.append(p)
            else:
                image_only_paths.append(p)
            media_items_meta.append({"path": str(p), "kind": kind})

        mr_status = "completed" if (media_paths and counts["missing"] == 0) else ("partial" if media_paths else ("skipped" if not media_urls else "unavailable"))
        if not (not settings.local_only_mode and counts["missing"] > 0):
            db.upsert_stage_checkpoint(
                post_id=post_id,
                stage_key="media_retrieval",
                input_fingerprint=mr_in_fp,
                config_fingerprint=mr_cfg_fp,
                algorithm_version=STAGE_ALGORITHM_VERSIONS["media_retrieval"],
                status=mr_status,
                output={
                    "media_items": media_items_meta,
                    "missing_media_count": counts["missing"],
                    "invalid_media_count": counts["invalid"],
                },
                artifact_refs=[str(p) for p in media_paths],
                job_lease=job_lease,
            )

    # 2a. video_frames & 2b. audio_extraction independent checkpoints
    video_digests = hash_paths(video_paths)
    vf_in_fp = fingerprint_data({"video_digests": video_digests})
    vf_cfg_fp = fingerprint_data({"min_frames": settings.frame_sample_min, "max_frames": settings.frame_sample_max})
    ae_in_fp = fingerprint_data({"video_digests": video_digests})
    ae_cfg_fp = fingerprint_data({"extract": "audio_16k_mono_v1"})

    vf_cp = select_reusable_checkpoint(
        checkpoints,
        "video_frames",
        input_fp=vf_in_fp,
        config_fp=vf_cfg_fp,
        post_dir=post_dir,
        force_reanalysis=force_full_reanalysis,
        validate_media_artifacts=True,
    )
    ae_cp = select_reusable_checkpoint(
        checkpoints,
        "audio_extraction",
        input_fp=ae_in_fp,
        config_fp=ae_cfg_fp,
        post_dir=post_dir,
        force_reanalysis=force_full_reanalysis,
        validate_media_artifacts=False,
    )

    vf_reused = vf_cp is not None
    ae_reused = ae_cp is not None
    extracted_frames: list[Path] = []
    frame_timestamps: list[float] = []
    video_duration = 0.0
    audio_path: Path | None = None

    if vf_reused:
        vf_out = vf_cp["output"]
        extracted_frames = [Path(p) for p in (vf_out.get("frame_paths") or [])]
        frame_timestamps = [float(t) for t in (vf_out.get("frame_timestamps") or [])]
        video_duration = float(vf_out.get("duration") or 0.0)
    if ae_reused:
        ae_out = ae_cp["output"]
        raw_audio = ae_out.get("audio_path")
        audio_path = Path(raw_audio) if raw_audio else None
        if video_duration == 0.0:
            video_duration = float(ae_out.get("duration") or 0.0)

    if not video_paths:
        if not vf_reused:
            db.upsert_stage_checkpoint(
                post_id=post_id,
                stage_key="video_frames",
                input_fingerprint=vf_in_fp,
                config_fingerprint=vf_cfg_fp,
                algorithm_version=STAGE_ALGORITHM_VERSIONS["video_frames"],
                status="skipped",
                output={"frame_paths": [], "frame_timestamps": [], "duration": 0.0},
                artifact_refs=[],
                job_lease=job_lease,
            )
        if not ae_reused:
            db.upsert_stage_checkpoint(
                post_id=post_id,
                stage_key="audio_extraction",
                input_fingerprint=ae_in_fp,
                config_fingerprint=ae_cfg_fp,
                algorithm_version=STAGE_ALGORITHM_VERSIONS["audio_extraction"],
                status="skipped",
                output={"audio_path": None, "duration": 0.0},
                artifact_refs=[],
                job_lease=job_lease,
            )
    elif not vf_reused or not ae_reused:
        need_frames = not vf_reused
        need_audio = not ae_reused
        new_frames: list[Path] = []
        new_timestamps: list[float] = []
        new_audio: Path | None = None
        max_dur = 0.0

        # Extract into isolated temp subdir when preserving the other already-valid checkpoint output
        work_dir = post_dir if (need_frames and need_audio) else (post_dir / "_extract_stage_tmp")
        if work_dir != post_dir:
            shutil.rmtree(work_dir, ignore_errors=True)
            work_dir.mkdir(parents=True, exist_ok=True)
            if need_frames:
                final_frames_dir = post_dir / "frames"
                final_frames_dir.mkdir(parents=True, exist_ok=True)
                for existing_f in final_frames_dir.iterdir():
                    if existing_f.is_file():
                        existing_f.unlink()
        try:
            for vpath in video_paths:
                frames, a_path, dur, ts_list = extract_video_frames_and_audio(
                    vpath,
                    work_dir,
                    post_id=post_id,
                    min_frames=settings.frame_sample_min,
                    max_frames=settings.frame_sample_max,
                )
                max_dur = max(max_dur, dur)
                if need_frames:
                    if work_dir == post_dir:
                        new_frames.extend(frames)
                    else:
                        final_frames_dir = post_dir / "frames"
                        for src_f in frames:
                            dest_f = final_frames_dir / src_f.name
                            shutil.move(str(src_f), str(dest_f))
                            new_frames.append(dest_f)
                    new_timestamps.extend(ts_list)
                if need_audio and a_path is not None and new_audio is None:
                    if work_dir == post_dir:
                        new_audio = a_path
                    else:
                        dest_audio = post_dir / a_path.name
                        shutil.move(str(a_path), str(dest_audio))
                        new_audio = dest_audio
        finally:
            if work_dir != post_dir:
                shutil.rmtree(work_dir, ignore_errors=True)

        if need_frames:
            extracted_frames = new_frames
            frame_timestamps = new_timestamps
            video_duration = max(video_duration, max_dur)
            db.upsert_stage_checkpoint(
                post_id=post_id,
                stage_key="video_frames",
                input_fingerprint=vf_in_fp,
                config_fingerprint=vf_cfg_fp,
                algorithm_version=STAGE_ALGORITHM_VERSIONS["video_frames"],
                status="completed" if extracted_frames else "unavailable",
                output={
                    "frame_paths": [str(p) for p in extracted_frames],
                    "frame_timestamps": frame_timestamps,
                    "duration": video_duration,
                },
                artifact_refs=[str(p) for p in extracted_frames],
                job_lease=job_lease,
            )
        if need_audio:
            audio_path = new_audio
            video_duration = max(video_duration, max_dur)
            db.upsert_stage_checkpoint(
                post_id=post_id,
                stage_key="audio_extraction",
                input_fingerprint=ae_in_fp,
                config_fingerprint=ae_cfg_fp,
                algorithm_version=STAGE_ALGORITHM_VERSIONS["audio_extraction"],
                status="completed" if audio_path else "skipped",
                output={"audio_path": str(audio_path) if audio_path else None, "duration": video_duration},
                artifact_refs=[str(audio_path)] if audio_path else [],
                job_lease=job_lease,
            )

    all_images = [*image_only_paths, *extracted_frames]
    unavail = compute_unavailable_layers_for_media(
        post,
        video_paths=video_paths,
        image_paths=all_images,
        missing_media_count=counts["missing"],
        invalid_media_count=counts["invalid"],
    )
    media_res = MediaExtractionResult(
        media_paths=media_paths,
        image_paths=all_images,
        video_paths=video_paths,
        audio_path=audio_path,
        video_duration_seconds=video_duration,
        frame_timestamps=frame_timestamps,
        unavailable_layers=unavail,
        missing_media_count=counts["missing"],
        invalid_media_count=counts["invalid"],
    )
    return media_res, mr_reused, vf_reused, ae_reused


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
    force_full_reanalysis: bool = False,
    expected_edit_revision: int = 0,
    expected_evidence_revision: int = 1,
    expected_privacy_revision: int = 1,
    job_lease: JobLeaseContext | None = None,
    log: Any = None,
) -> dict[str, Any]:
    post_id = post["id"]
    checkpoints = db.get_stage_checkpoints(post_id)
    cache_root = settings.resolve_path(settings.media_cache_dir)
    post_dir = _safe_post_cache_dir(cache_root, post_id)

    # 2. Media download/cache + decoupled video_frames & audio_extraction checkpoints
    _assert_lease_if_bound(db, job_lease, post_id)
    tracker.start_stage("media", "Retrieving and validating media assets...")
    media_res, mr_reused, vf_reused, ae_reused = _prepare_media_with_checkpoints(
        db,
        settings,
        post,
        checkpoints=checkpoints,
        force_full_reanalysis=force_full_reanalysis,
        job_lease=job_lease,
    )
    reused_suffix = " (reused checkpoint)" if (mr_reused and (vf_reused or not media_res.video_paths) and (ae_reused or not media_res.video_paths)) else ""
    unavail_set = set(media_res.unavailable_layers)
    if "thumbnail_only" in unavail_set:
        tracker.finish_stage("media", "partial", f"Thumbnail available; Reel video unavailable.{reused_suffix}")
    elif "partial_media_extraction" in unavail_set:
        tracker.finish_stage(
            "media",
            "partial",
            f"{len(media_res.media_paths)} media asset(s) ready; {media_res.missing_media_count + media_res.invalid_media_count} unavailable.{reused_suffix}",
        )
    elif "visual_analysis" in unavail_set:
        tracker.finish_stage("media", "unavailable", f"Expected media missing or invalid.{reused_suffix}")
    elif not media_res.media_paths:
        tracker.finish_stage("media", "skipped", f"Text-only post; no media URLs.{reused_suffix}")
    elif media_res.video_paths:
        tracker.finish_stage(
            "media",
            "completed",
            f"{len(media_res.video_paths)} video(s), {len(media_res.image_paths)} frame(s) extracted.{reused_suffix}",
        )
    else:
        tracker.finish_stage("media", "completed", f"{len(media_res.media_paths)} image asset(s) cached.{reused_suffix}")

    # 3. On-screen text OCR (checkpointed)
    tracker.start_stage("ocr", "Extracting on-screen text...")
    ocr_in_fp = fingerprint_data(
        {
            "image_digests": hash_paths(media_res.image_paths),
            "ocr_unavailable": "ocr" in unavail_set,
        }
    )
    ocr_cfg_fp = fingerprint_data({"ocr_engine": settings.ocr_engine})
    ocr_cp = select_reusable_checkpoint(
        checkpoints,
        "ocr",
        input_fp=ocr_in_fp,
        config_fp=ocr_cfg_fp,
        post_dir=post_dir,
        force_reanalysis=force_full_reanalysis,
    )
    if ocr_cp is not None:
        ocr_out = ocr_cp["output"]
        ocr_res = OCRResult(
            per_image=list(ocr_out.get("per_image") or []),
            combined_text=str(ocr_out.get("combined_text") or ""),
            engine_used=str(ocr_out.get("engine_used") or "checkpoint"),
        )
        ocr_reused_note = " (reused checkpoint)"
    else:
        ocr_res = extract_ocr_from_images(
            media_res.image_paths,
            post_id=post_id,
            preferred_engine=settings.ocr_engine,
            ocr_fn=ocr_fn,
        )
        ocr_status = (
            "unavailable"
            if ("ocr" in unavail_set or (media_res.image_paths and ocr_res.engine_used == "none"))
            else ("skipped" if not media_res.image_paths else "completed")
        )
        db.upsert_stage_checkpoint(
            post_id=post_id,
            stage_key="ocr",
            input_fingerprint=ocr_in_fp,
            config_fingerprint=ocr_cfg_fp,
            algorithm_version=STAGE_ALGORITHM_VERSIONS["ocr"],
            status=ocr_status,
            output={
                "per_image": ocr_res.per_image,
                "combined_text": ocr_res.combined_text,
                "engine_used": ocr_res.engine_used,
            },
            job_lease=job_lease,
        )
        ocr_reused_note = ""

    if "ocr" in unavail_set:
        tracker.finish_stage("ocr", "unavailable", f"Skipped because visual media is unavailable.{ocr_reused_note}")
    elif not media_res.image_paths:
        tracker.finish_stage("ocr", "skipped", f"No images or frames available for OCR.{ocr_reused_note}")
    elif ocr_res.engine_used == "none":
        tracker.finish_stage("ocr", "unavailable", f"No OCR engine available.{ocr_reused_note}")
    elif ocr_res.combined_text:
        tracker.finish_stage(
            "ocr",
            "completed",
            f"Text extracted from {len(ocr_res.per_image)} image(s) via {ocr_res.engine_used}.{ocr_reused_note}",
        )
    else:
        tracker.finish_stage(
            "ocr",
            "completed",
            f"OCR completed across {len(ocr_res.per_image)} image(s); no text found.{ocr_reused_note}",
        )

    # 4. Audio classification + gated faster-whisper speech transcription (checkpointed)
    tracker.start_stage("audio", "Classifying audio and transcribing speech...")
    audio_digests = hash_paths([media_res.audio_path]) if media_res.audio_path else []
    audio_in_fp = fingerprint_data(
        {
            "audio_digests": audio_digests,
            "audio_unavailable": "audio_classification" in unavail_set,
        }
    )
    audio_cfg_fp = fingerprint_data(
        {
            "whisper_model": settings.whisper_model,
            "whisper_device": settings.whisper_device,
            "local_only_mode": settings.local_only_mode,
        }
    )
    audio_cp = select_reusable_checkpoint(
        checkpoints,
        "audio_analysis",
        input_fp=audio_in_fp,
        config_fp=audio_cfg_fp,
        post_dir=post_dir,
        force_reanalysis=force_full_reanalysis,
    )
    if audio_cp is not None:
        a_out = audio_cp["output"]
        audio_res = AudioAnalysisResult(
            classification=str(a_out.get("classification") or "none"),
            speech_ratio=float(a_out.get("speech_ratio") or 0.0),
            transcript=str(a_out.get("transcript") or ""),
            reason=str(a_out.get("reason") or "checkpoint"),
        )
        audio_reused_note = " (reused checkpoint)"
    else:
        audio_res = analyze_post_audio(
            post,
            media_res.audio_path,
            whisper_model=settings.whisper_model,
            whisper_device=settings.whisper_device,
            local_only_mode=settings.local_only_mode,
            media_unavailable=("audio_classification" in unavail_set),
            transcribe_fn=transcribe_fn,
        )
        aa_status = (
            "unavailable"
            if ("audio_classification" in unavail_set or audio_res.classification == "unavailable")
            else ("skipped" if audio_res.classification == "none" else ("completed" if audio_res.transcript or audio_res.classification in ("silence", "background_music") else "partial"))
        )
        db.upsert_stage_checkpoint(
            post_id=post_id,
            stage_key="audio_analysis",
            input_fingerprint=audio_in_fp,
            config_fingerprint=audio_cfg_fp,
            algorithm_version=STAGE_ALGORITHM_VERSIONS["audio_analysis"],
            status=aa_status,
            output={
                "classification": audio_res.classification,
                "speech_ratio": audio_res.speech_ratio,
                "transcript": audio_res.transcript,
                "reason": audio_res.reason,
            },
            job_lease=job_lease,
        )
        audio_reused_note = ""

    if "audio_classification" in unavail_set or audio_res.classification == "unavailable":
        tracker.finish_stage("audio", "unavailable", f"Video/audio media unavailable.{audio_reused_note}")
    elif audio_res.classification == "none":
        tracker.finish_stage("audio", "skipped", f"No audio stream present.{audio_reused_note}")
    elif audio_res.classification == "silence":
        tracker.finish_stage("audio", "completed", f"Audio classified as silence; transcription skipped.{audio_reused_note}")
    elif audio_res.classification == "background_music":
        tracker.finish_stage("audio", "completed", f"Audio classified as background_music; lyrics excluded.{audio_reused_note}")
    elif audio_res.transcript:
        tracker.finish_stage(
            "audio",
            "completed",
            f"Classified as {audio_res.classification}; transcribed ({len(audio_res.transcript)} chars).{audio_reused_note}",
        )
    else:
        tracker.finish_stage("audio", "partial", f"Classified as {audio_res.classification}; no transcript produced.{audio_reused_note}")

    # 5. Visual description (checkpointed)
    _assert_lease_if_bound(db, job_lease, post_id)
    ensure_analysis_dispatch_allowed(db, settings, operation="vision")
    # Refresh live persisted post state right before outbound vision decision
    live_post_before_vision = db.get_post(post_id)
    if live_post_before_vision is not None:
        if int(live_post_before_vision.get("privacy_revision") or 1) != expected_privacy_revision:
            raise PrivacyRevokedMidRunError(
                f"Privacy revision changed ({expected_privacy_revision} -> {int(live_post_before_vision.get('privacy_revision') or 1)}) before vision stage.",
                post_id=post_id,
                operation="vision",
                reason="privacy_revision_changed",
            )
        if int(live_post_before_vision.get("evidence_revision") or 1) != expected_evidence_revision:
            raise StaleEvidenceMidRunError(
                f"Evidence revision changed ({expected_evidence_revision} -> {int(live_post_before_vision.get('evidence_revision') or 1)}) before vision stage.",
                post_id=post_id,
                operation="vision",
                reason="evidence_revision_changed",
            )
        post = live_post_before_vision
    tracker.start_stage("vision", "Describing visual content...")
    privacy_policy = resolve_outbound_privacy_policy(settings)
    post_privacy = classify_post_privacy(post, settings=settings, policy=privacy_policy)
    target_is_external_cloud = resolve_target_is_external_cloud(settings)
    privacy_fp = {
        "policy": privacy_policy.fingerprint(),
        "post": post_privacy.fingerprint(),
        "target_is_external_cloud": target_is_external_cloud,
    }
    media_cloud_restricted = is_media_cloud_restricted(post, settings=settings, policy=privacy_policy)
    prior_cached_visuals = list((checkpoints.get("vision") or {}).get("output", {}).get("visual_descriptions") or [])
    if media_cloud_restricted and media_res.image_paths and "visual_privacy_restricted" not in unavail_set:
        media_res.unavailable_layers.append("visual_privacy_restricted")
        unavail_set.add("visual_privacy_restricted")
    if post_privacy.private_post_restricted and target_is_external_cloud:
        for layer_name in ("cloud_privacy_restricted", "reconciliation_privacy_restricted", "factcheck_privacy_restricted"):
            if layer_name not in unavail_set:
                media_res.unavailable_layers.append(layer_name)
                unavail_set.add(layer_name)

    vis_provider, vis_model = active_llm_descriptor(settings, modality="vision")
    vis_in_fp = fingerprint_data(
        {
            "image_digests": hash_paths(media_res.image_paths),
            "media_type": post.get("media_type", "unknown"),
            "visual_unavailable": "visual_analysis" in unavail_set,
            "media_cloud_restricted": media_cloud_restricted,
        }
    )
    vis_cfg_fp = fingerprint_data(
        {
            "provider": vis_provider,
            "model": vis_model,
            "local_only_mode": settings.local_only_mode,
            "privacy": privacy_fp,
        }
    )
    vis_cp = select_reusable_checkpoint(
        checkpoints,
        "vision",
        input_fp=vis_in_fp,
        config_fp=vis_cfg_fp,
        post_dir=post_dir,
        force_reanalysis=force_full_reanalysis,
    )
    if media_cloud_restricted:
        visual_descriptions = []
        vis_status = "skipped"
        if vis_cp is None:
            db.upsert_stage_checkpoint(
                post_id=post_id,
                stage_key="vision",
                input_fingerprint=vis_in_fp,
                config_fingerprint=vis_cfg_fp,
                algorithm_version=STAGE_ALGORITHM_VERSIONS["vision"],
                status=vis_status,
                output={"visual_descriptions": [], "privacy_restricted": True},
                provider=vis_provider,
                model=vis_model,
                job_lease=job_lease,
                expected_privacy_revision=expected_privacy_revision,
            )
            vis_reused_note = ""
        else:
            vis_reused_note = " (reused checkpoint)"
    elif vis_cp is not None:
        visual_descriptions = list(vis_cp["output"].get("visual_descriptions") or [])
        vis_reused_note = " (reused checkpoint)"
    else:
        visual_descriptions = describe_visuals(
            router,
            media_res.image_paths,
            post_id=post_id,
            media_type=post.get("media_type", "unknown"),
            expected_privacy_revision=expected_privacy_revision,
            expected_evidence_revision=expected_evidence_revision,
            job_lease=job_lease,
        )
        vis_status = (
            "unavailable"
            if "visual_analysis" in unavail_set
            else ("skipped" if not media_res.image_paths else ("partial" if "thumbnail_only" in unavail_set else "completed"))
        )
        db.upsert_stage_checkpoint(
            post_id=post_id,
            stage_key="vision",
            input_fingerprint=vis_in_fp,
            config_fingerprint=vis_cfg_fp,
            algorithm_version=STAGE_ALGORITHM_VERSIONS["vision"],
            status=vis_status,
            output={"visual_descriptions": visual_descriptions},
            provider=vis_provider,
            model=vis_model,
            job_lease=job_lease,
            expected_privacy_revision=expected_privacy_revision,
        )
        vis_reused_note = ""

    if media_cloud_restricted and media_res.image_paths:
        tracker.finish_stage("vision", "skipped", f"Visual upload withheld by cloud media privacy policy.{vis_reused_note}")
    elif "visual_analysis" in unavail_set:
        tracker.finish_stage("vision", "unavailable", f"Visual analysis unavailable (missing/invalid media).{vis_reused_note}")
    elif not media_res.image_paths:
        tracker.finish_stage("vision", "skipped", f"No visual assets to describe.{vis_reused_note}")
    elif "thumbnail_only" in unavail_set:
        tracker.finish_stage("vision", "partial", f"Thumbnail described; Reel video frames unavailable.{vis_reused_note}")
    else:
        tracker.finish_stage("vision", "completed", f"Described {len(media_res.image_paths)} image/frame(s).{vis_reused_note}")

    for dep_attempt in range(2):
        if dep_attempt > 0:
            checkpoints = db.get_stage_checkpoints(post_id)

        try:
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

            # 7. Reconciliation LLM call across all signals (checkpointed)
            _assert_lease_if_bound(db, job_lease, post_id)
            ensure_analysis_dispatch_allowed(db, settings, operation="reconciliation")
            live_post_before_rec = db.get_post(post_id)
            if live_post_before_rec is None:
                raise StaleEvidenceMidRunError(
                    f"Post {post_id} missing before reconciliation.",
                    post_id=post_id,
                    operation="reconciliation",
                    reason="post_missing",
                )
            if int(live_post_before_rec.get("privacy_revision") or 1) != expected_privacy_revision:
                raise PrivacyRevokedMidRunError(
                    f"Privacy revision changed ({expected_privacy_revision} -> {int(live_post_before_rec.get('privacy_revision') or 1)}) before reconciliation.",
                    post_id=post_id,
                    operation="reconciliation",
                    reason="privacy_revision_changed",
                )
            if int(live_post_before_rec.get("evidence_revision") or 1) != expected_evidence_revision:
                raise StaleEvidenceMidRunError(
                    f"Evidence revision changed ({expected_evidence_revision} -> {int(live_post_before_rec.get('evidence_revision') or 1)}) before reconciliation.",
                    post_id=post_id,
                    operation="reconciliation",
                    reason="evidence_revision_changed",
                )
            post = live_post_before_rec

            # Reload fresh DB rows for retrieved similar_posts so concurrently restricted posts are caught
            refreshed_similar: list[dict[str, Any]] = []
            for sp in similar_posts:
                sp_id = str(sp.get("id") or "").strip()
                fresh_sp = db.get_post(sp_id) if sp_id else None
                if sp_id and fresh_sp is None:
                    continue
                refreshed_similar.append(fresh_sp if fresh_sp is not None else sp)
            similar_posts = refreshed_similar
            included_similar_deps = build_similar_post_dependencies(similar_posts, policy=privacy_policy)

            post_privacy = classify_post_privacy(post, settings=settings, policy=privacy_policy)
            privacy_fp["post"] = post_privacy.fingerprint()
            tracker.start_stage("reconcile", "Reconciling signals with AI model...")
            rec_provider, rec_model = active_llm_descriptor(settings, modality="text")
            rec_outbound_payload = prepare_reconciliation_inputs(
                post,
                ocr_text=ocr_res.combined_text,
                transcript=audio_res.transcript,
                audio_classification=audio_res.classification,
                visual_descriptions=visual_descriptions,
                existing_collections=existing_collections,
                similar_posts=similar_posts,
                policy=privacy_policy,
                settings=settings,
            )
            rec_in_fp = fingerprint_data(
                {
                    "payload": rec_outbound_payload,
                    "similar_post_dependencies": included_similar_deps,
                }
            )
            rec_cfg_fp = fingerprint_data(
                {
                    "provider": rec_provider,
                    "model": rec_model,
                    "local_only_mode": settings.local_only_mode,
                    "privacy": privacy_fp,
                }
            )
            rec_cp = select_reusable_checkpoint(
                checkpoints,
                "reconcile",
                input_fp=rec_in_fp,
                config_fp=rec_cfg_fp,
                post_dir=post_dir,
                force_reanalysis=force_full_reanalysis,
            )
            if rec_cp is not None:
                cp_deps = list((rec_cp.get("output") or {}).get("similar_post_dependencies") or [])
                deps_ok, _bad_dep, _bad_reason = validate_similar_post_dependencies(db, settings, cp_deps)
                if not deps_ok:
                    db.delete_stage_checkpoints(post_id, ["reconcile", "collection", "factcheck"])
                    checkpoints.pop("reconcile", None)
                    checkpoints.pop("collection", None)
                    checkpoints.pop("factcheck", None)
                    rec_cp = None

            reconcile_withheld_private = bool(post_privacy.private_post_restricted and target_is_external_cloud)
            if rec_cp is not None:
                ro = rec_cp["output"]
                active_deps = list(ro.get("similar_post_dependencies") or [])
                reconciled = ReconciledAnalysis(
                    about=str(ro.get("about") or ""),
                    content_type=str(ro.get("content_type") or "other"),
                    summary=str(ro.get("summary") or ""),
                    tags=list(ro.get("tags") or []),
                    claims=list(ro.get("claims") or []),
                    why_saved=str(ro.get("why_saved") or ""),
                    suggested_collection=ro.get("suggested_collection"),
                    confidence=float(ro.get("confidence") or 0.0),
                    signals_mismatch=bool(ro.get("signals_mismatch")),
                    signals_mismatch_reason=ro.get("signals_mismatch_reason"),
                    raw_json=dict(ro.get("raw_json") or {}),
                    similar_post_dependencies=active_deps,
                )
                rec_reused_note = " (reused checkpoint)"
            elif reconcile_withheld_private:
                active_deps = []
                reconciled = ReconciledAnalysis(
                    about="Private post withheld from external cloud AI.",
                    content_type="general",
                    summary="Private post preserved locally; external cloud analysis was withheld by privacy policy.",
                    tags=[],
                    claims=[],
                    why_saved="Private post preserved locally.",
                    suggested_collection=None,
                    propose_new_collection=False,
                    confidence=0.0,
                    signals_mismatch=False,
                    signals_mismatch_reason=None,
                    raw_json={"privacy_restricted": True, "reason": "private_post_restricted"},
                    similar_post_dependencies=[],
                )
                db.upsert_stage_checkpoint(
                    post_id=post_id,
                    stage_key="reconcile",
                    input_fingerprint=rec_in_fp,
                    config_fingerprint=rec_cfg_fp,
                    algorithm_version=STAGE_ALGORITHM_VERSIONS["reconcile"],
                    status="skipped",
                    output={
                        "about": reconciled.about,
                        "content_type": reconciled.content_type,
                        "summary": reconciled.summary,
                        "tags": reconciled.tags,
                        "claims": reconciled.claims,
                        "why_saved": reconciled.why_saved,
                        "suggested_collection": reconciled.suggested_collection,
                        "confidence": reconciled.confidence,
                        "signals_mismatch": reconciled.signals_mismatch,
                        "signals_mismatch_reason": reconciled.signals_mismatch_reason,
                        "raw_json": reconciled.raw_json,
                        "similar_post_dependencies": [],
                    },
                    provider="local_privacy_guard",
                    model="withheld",
                    job_lease=job_lease,
                    expected_privacy_revision=expected_privacy_revision,
                )
                rec_reused_note = ""
            else:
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
                    privacy_policy=privacy_policy,
                    expected_privacy_revision=expected_privacy_revision,
                    expected_evidence_revision=expected_evidence_revision,
                    job_lease=job_lease,
                )
                active_deps = list(reconciled.similar_post_dependencies)
                db.upsert_stage_checkpoint(
                    post_id=post_id,
                    stage_key="reconcile",
                    input_fingerprint=rec_in_fp,
                    config_fingerprint=rec_cfg_fp,
                    algorithm_version=STAGE_ALGORITHM_VERSIONS["reconcile"],
                    status="completed",
                    output={
                        "about": reconciled.about,
                        "content_type": reconciled.content_type,
                        "summary": reconciled.summary,
                        "tags": reconciled.tags,
                        "claims": reconciled.claims,
                        "why_saved": reconciled.why_saved,
                        "suggested_collection": reconciled.suggested_collection,
                        "confidence": reconciled.confidence,
                        "signals_mismatch": reconciled.signals_mismatch,
                        "signals_mismatch_reason": reconciled.signals_mismatch_reason,
                        "raw_json": reconciled.raw_json,
                        "similar_post_dependencies": active_deps,
                    },
                    provider=rec_provider,
                    model=rec_model,
                    job_lease=job_lease,
                    expected_privacy_revision=expected_privacy_revision,
                )
                rec_reused_note = ""

            if reconcile_withheld_private:
                tracker.finish_stage(
                    "reconcile",
                    "skipped",
                    f"Private post withheld from external cloud AI (kept locally; review needed).{rec_reused_note}",
                )
            else:
                tracker.finish_stage(
                    "reconcile",
                    "completed",
                    f"Type '{reconciled.content_type}', confidence {reconciled.confidence:.2f}"
                    + (" (needs review)" if reconciled.confidence < settings.confidence_threshold else "")
                    + (" [signals mismatch]" if reconciled.signals_mismatch else "")
                    + rec_reused_note,
                )

            # 8. Collection suggestion refinement (checkpointed, local deterministic personalization)
            tracker.start_stage("collection", "Evaluating collection recommendation...")
            col_in_fp = fingerprint_data(
                {
                    "about": reconciled.about,
                    "summary": reconciled.summary,
                    "tags": reconciled.tags,
                    "suggested_collection": reconciled.suggested_collection,
                    "existing_collections": existing_collections,
                    "final_collection": post.get("final_collection"),
                    "user_note": post.get("user_note"),
                    "user_reason": post.get("user_reason"),
                    "user_tags": post.get("user_tags") or [],
                    "similar_collections": [
                        (sp.get("id"), sp.get("final_collection") or sp.get("suggested_collection"))
                        for sp in similar_posts
                    ],
                    "similar_post_dependencies": active_deps,
                }
            )
            col_cfg_fp = fingerprint_data({"algo": "collection_pref_v2"})
            col_cp = select_reusable_checkpoint(
                checkpoints,
                "collection",
                input_fp=col_in_fp,
                config_fp=col_cfg_fp,
                post_dir=post_dir,
                force_reanalysis=force_full_reanalysis,
            )
            if col_cp is not None:
                col_deps_ok, _b1, _r1 = validate_similar_post_dependencies(db, settings, active_deps)
                if not col_deps_ok:
                    col_cp = None
            if col_cp is not None:
                suggested_collection = col_cp["output"].get("suggested_collection")
                proposed_new = bool(col_cp["output"].get("proposed_new"))
                col_reused_note = " (reused checkpoint)"
            else:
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
                db.upsert_stage_checkpoint(
                    post_id=post_id,
                    stage_key="collection",
                    input_fingerprint=col_in_fp,
                    config_fingerprint=col_cfg_fp,
                    algorithm_version=STAGE_ALGORITHM_VERSIONS["collection"],
                    status="completed",
                    output={
                        "suggested_collection": suggested_collection,
                        "proposed_new": proposed_new,
                        "similar_post_dependencies": active_deps,
                    },
                    job_lease=job_lease,
                    expected_privacy_revision=expected_privacy_revision,
                )
                col_reused_note = ""

            tracker.finish_stage(
                "collection",
                "completed",
                f"Suggested '{suggested_collection or 'None'}'"
                + (" (new collection proposed)" if proposed_new else " (matched existing collection)")
                + col_reused_note,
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

            # 9. Separate fact-check pass (checkpointed cleanly; incomplete evaluations never marked completed)
            tracker.start_stage("factcheck", "Checking extracted factual claims...")
            fc_provider, fc_model = active_llm_descriptor(settings, modality="text")
            restricted_ev_texts: list[str] = []
            if post_privacy.derived_media_evidence_restricted or media_cloud_restricted:
                restricted_ev_texts = [
                    x
                    for x in [
                        ocr_res.combined_text,
                        audio_res.transcript,
                        *list(post.get("visual_descriptions") or []),
                        *prior_cached_visuals,
                    ]
                    if str(x or "").strip()
                ]
            fc_in_fp = fingerprint_data(
                {
                    "claims": reconciled.claims,
                    "restricted_evidence_fp": fingerprint_data(restricted_ev_texts) if restricted_ev_texts else "",
                    "private_post_restricted": post_privacy.private_post_restricted,
                    "similar_post_dependencies": active_deps,
                }
            )
            fc_cfg_fp = fingerprint_data(
                {
                    "local_only_mode": settings.local_only_mode,
                    "provider": fc_provider,
                    "model": fc_model,
                    "privacy": privacy_fp,
                }
            )
            fc_cp = select_reusable_checkpoint(
                checkpoints,
                "factcheck",
                input_fp=fc_in_fp,
                config_fp=fc_cfg_fp,
                post_dir=post_dir,
                force_reanalysis=force_full_reanalysis,
            )
            if fc_cp is not None:
                fc_deps_ok, _b2, _r2 = validate_similar_post_dependencies(
                    db, settings, fc_cp["output"].get("similar_post_dependencies") or active_deps
                )
                if not fc_deps_ok:
                    db.delete_stage_checkpoints(post_id, ["factcheck"])
                    checkpoints.pop("factcheck", None)
                    fc_cp = None

            fact_check_results: list[dict[str, Any]] = []
            fact_check_status = "not_applicable"
            fc_reused_note = ""
            if fc_cp is not None:
                fact_check_results = list(fc_cp["output"].get("results") or [])
                fact_check_status = str(fc_cp["output"].get("status") or "not_applicable")
                fc_reused_note = " (reused checkpoint)"
            else:
                fc_has_failures = False
                if post_privacy.private_post_restricted:
                    fact_check_results, fact_check_status, fc_has_failures = [], "skipped_privacy_restricted", False
                elif reconciled.claims:
                    _assert_lease_if_bound(db, job_lease, post_id)
                    ensure_analysis_dispatch_allowed(db, settings, operation="factcheck")
                    ensure_outbound_dispatch_authorized(
                        db,
                        settings,
                        post_id=post_id,
                        expected_privacy_revision=expected_privacy_revision,
                        expected_evidence_revision=expected_evidence_revision,
                        job_lease=job_lease,
                        operation="factcheck_pass",
                        similar_post_dependencies=active_deps,
                        require_post_record=True,
                    )
                    if fact_checker_fn is not None:
                        fact_check_results, fact_check_status = fact_checker_fn(post, reconciled.claims)
                        fc_has_failures = fact_check_status in ("failed", "error", "unavailable", "deferred", "partially_checked")
                    else:
                        fact_check_results, fact_check_status, fc_has_failures = evaluate_fact_check_pass(
                            router,
                            post,
                            reconciled.claims,
                            local_only_mode=settings.local_only_mode,
                            settings=settings,
                            restricted_evidence_texts=restricted_ev_texts,
                            expected_privacy_revision=expected_privacy_revision,
                            expected_evidence_revision=expected_evidence_revision,
                            job_lease=job_lease,
                            similar_post_dependencies=active_deps,
                        )

                if fact_check_status == "checked":
                    db.upsert_stage_checkpoint(
                        post_id=post_id,
                        stage_key="factcheck",
                        input_fingerprint=fc_in_fp,
                        config_fingerprint=fc_cfg_fp,
                        algorithm_version=STAGE_ALGORITHM_VERSIONS["factcheck"],
                        status="completed",
                        output={
                            "results": fact_check_results,
                            "status": fact_check_status,
                            "similar_post_dependencies": active_deps,
                        },
                        provider=fc_provider if reconciled.claims else None,
                        model=fc_model if reconciled.claims else None,
                        job_lease=job_lease,
                        expected_privacy_revision=expected_privacy_revision,
                    )
                elif fact_check_status in ("not_applicable", "skipped_local_only", "skipped_privacy_restricted", "skipped_unusable_query"):
                    db.upsert_stage_checkpoint(
                        post_id=post_id,
                        stage_key="factcheck",
                        input_fingerprint=fc_in_fp,
                        config_fingerprint=fc_cfg_fp,
                        algorithm_version=STAGE_ALGORITHM_VERSIONS["factcheck"],
                        status="skipped",
                        output={
                            "results": fact_check_results,
                            "status": fact_check_status,
                            "similar_post_dependencies": active_deps,
                        },
                        provider=None,
                        model=None,
                        job_lease=job_lease,
                        expected_privacy_revision=expected_privacy_revision,
                    )
                    if fact_check_status == "skipped_unusable_query" and not post_privacy.private_post_restricted:
                        prior_fc = (post.get("previous_analysis") or {})
                        prev_results = prior_fc.get("fact_check_results") or post.get("fact_check_results") or []
                        prev_status = prior_fc.get("fact_check_status") or post.get("fact_check_status")
                        if prev_status == "checked" and prev_results and not fact_check_results:
                            fact_check_results = prev_results
                elif fact_check_status == "partially_checked" and not fc_has_failures:
                    db.upsert_stage_checkpoint(
                        post_id=post_id,
                        stage_key="factcheck",
                        input_fingerprint=fc_in_fp,
                        config_fingerprint=fc_cfg_fp,
                        algorithm_version=STAGE_ALGORITHM_VERSIONS["factcheck"],
                        status="partial",
                        output={
                            "results": fact_check_results,
                            "status": fact_check_status,
                            "similar_post_dependencies": active_deps,
                        },
                        provider=fc_provider,
                        model=fc_model,
                        job_lease=job_lease,
                        expected_privacy_revision=expected_privacy_revision,
                    )
                elif fact_check_status in ("failed", "error", "unavailable", "deferred", "partially_checked"):
                    db.delete_stage_checkpoints(post_id, ["factcheck"])
                    if fact_check_status in ("failed", "error", "unavailable", "deferred"):
                        prior_fc = (post.get("previous_analysis") or {})
                        prev_results = prior_fc.get("fact_check_results") or post.get("fact_check_results") or []
                        prev_status = prior_fc.get("fact_check_status") or post.get("fact_check_status")
                        if prev_status == "checked" and prev_results and not fact_check_results:
                            fact_check_results = prev_results

            if post_privacy.private_post_restricted or fact_check_status == "skipped_privacy_restricted":
                tracker.finish_stage("factcheck", "skipped", f"Fact-check withheld by privacy policy.{fc_reused_note}")
            elif not reconciled.claims:
                tracker.finish_stage("factcheck", "skipped", f"No factual claims were extracted.{fc_reused_note}")
            elif fact_check_status == "skipped_local_only":
                tracker.finish_stage("factcheck", "skipped", f"Fact-check skipped because LOCAL_ONLY_MODE is enabled.{fc_reused_note}")
            elif fact_check_status == "skipped_unusable_query":
                tracker.finish_stage("factcheck", "skipped", f"No evaluable search queries remained after sanitization.{fc_reused_note}")
            elif fact_check_status == "not_applicable":
                tracker.finish_stage("factcheck", "skipped", f"Extracted statements were opinions, not checkable claims.{fc_reused_note}")
            elif fact_check_status == "partially_checked":
                tracker.finish_stage("factcheck", "partial", f"Partially checked {len(fact_check_results)} claim(s); one or more excluded or failed.")
            elif fact_check_status in ("unavailable", "deferred"):
                tracker.finish_stage("factcheck", "unavailable", "Fact-check unavailable or deferred.")
            elif fact_check_status in ("failed", "error"):
                tracker.finish_stage("factcheck", "failed", "Fact-check evaluation failed.")
            else:
                tracker.finish_stage("factcheck", "completed", f"Checked {len(fact_check_results)} claim(s).{fc_reused_note}")

            # 10. Atomic publication (never clobbering concurrent user edits, stale revisions, or revoked dependencies)
            _assert_lease_if_bound(db, job_lease, post_id)
            tracker.start_stage("finalize", "Saving final analysis and updating similarity index...")
            now = utc_now_iso()
            updated, concurrent_edit = db.publish_analysis_atomically(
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
                },
                expected_edit_revision=expected_edit_revision,
                expected_evidence_revision=expected_evidence_revision,
                expected_privacy_revision=expected_privacy_revision,
                expected_similar_dependencies=active_deps,
                job_lease=job_lease,
            )
            break
        except DependencyPrivacyRevokedError as dep_exc:
            db.delete_stage_checkpoints(post_id, ["reconcile", "collection", "factcheck"])
            if dep_attempt == 0:
                if log is not None:
                    log.warning(
                        "Related post dependency restricted mid-run; purging tainted derived checkpoints and recomputing",
                        extra={"dependency_post_id": dep_exc.dependency_post_id, "reason": dep_exc.reason},
                    )
                continue
            raise

    if updated and updated.get("analysis_stale"):
        tracker.finish_stage(
            "finalize",
            "partial",
            "Material evidence changed during active run; analysis marked stale and queued for refresh.",
        )
        final_progress = tracker.complete_pipeline("stale_refresh_needed")
        updated = db.get_post(post_id) or updated
    elif updated:
        emb_in_fp = fingerprint_data(
            {
                "summary": updated.get("ai_summary"),
                "about": updated.get("about"),
                "tags": updated.get("tags") or [],
                "user_note": updated.get("user_note"),
                "user_reason": updated.get("user_reason"),
            }
        )
        emb_cfg_fp = fingerprint_data(
            {
                "backend": settings.embedding_backend,
                "model": settings.embedding_model,
            }
        )
        emb_cp = select_reusable_checkpoint(
            checkpoints,
            "embedding",
            input_fp=emb_in_fp,
            config_fp=emb_cfg_fp,
            post_dir=post_dir,
            force_reanalysis=force_full_reanalysis,
        )
        if emb_cp is None or not updated.get("embedding"):
            if embedding_updater_fn is not None:
                embedding_updater_fn(updated)
            else:
                update_post_embedding(db, settings, updated, job_lease=job_lease)
            db.upsert_stage_checkpoint(
                post_id=post_id,
                stage_key="embedding",
                input_fingerprint=emb_in_fp,
                config_fingerprint=emb_cfg_fp,
                algorithm_version=STAGE_ALGORITHM_VERSIONS["embedding"],
                status="completed",
                output={"indexed": True},
                job_lease=job_lease,
            )
            emb_note = ""
        else:
            emb_note = " (reused embedding)"

        tracker.finish_stage(
            "finalize",
            "completed",
            f"Saved '{final_status}' result{emb_note}"
            + (" (preserved concurrent user edit)" if concurrent_edit else "."),
        )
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
