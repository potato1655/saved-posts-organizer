"""Persistent SQLite-backed job queue worker with exponential backoff."""

from __future__ import annotations

import os
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
import inspect
from typing import Any, Callable

from app.config import Settings
from app.containment import (
    AnalysisDispatchBlockedError,
    effective_primary_provider,
    ensure_analysis_dispatch_allowed,
    evaluate_analysis_dispatch,
)
from app.db import Database, JobLeaseContext, StaleLeaseError
from app.logging_setup import get_stage_logger
from app.privacy import (
    DependencyPrivacyRevokedError,
    PrivacyRevokedMidRunError,
    StaleEvidenceMidRunError,
)
from app.pipeline.runner import run_post_analysis, start_lease_heartbeat
from app.providers.base import (
    BudgetExceededError,
    ProviderUnavailableError,
    RateLimitError,
    classify_provider_failure,
    sanitize_error_message,
)
from app.providers.router import ProviderRouter


get_effective_processing_state = evaluate_analysis_dispatch


def compute_backoff_seconds(attempts: int, base_seconds: float = 5.0, retry_after: float | None = None) -> float:
    exp = base_seconds * (2 ** max(0, attempts - 1))
    capped = min(exp, 900.0)
    if retry_after is not None:
        return max(capped, float(retry_after))
    return capped


def process_one_job(
    db: Database,
    settings: Settings,
    router: ProviderRouter,
    *,
    analysis_fn: Callable[..., dict] | None = None,
    worker_id: str | None = None,
    lease_seconds: int = 300,
    ignore_pause: bool = False,
    respect_worker_enabled: bool = True,
) -> bool:
    """
    Fetches and executes at most one due job under durable ownership fencing.
    Returns True if a job was claimed and handled by this worker, False if skipped/idle or lease lost.
    """
    if respect_worker_enabled and not settings.enable_background_worker:
        return False

    info = evaluate_analysis_dispatch(db, settings)
    if info["state"] == "worker_disabled":
        return False
    if info["state"] == "manually_paused" and not ignore_pause:
        return False
    if info["state"] == "provider_suspended":
        return False

    primary_provider, primary_model = effective_primary_provider(settings)
    # Prevent repeated 5-second claims when adaptive routing is enabled and zero verified eligible models exist
    if settings.gemini_adaptive_routing_enabled and primary_provider == "gemini":
        sel_check = router.model_selector.select_candidates(operation="llm_call", read_only=True)
        if sel_check.selected is None and sel_check.error_category == "no_eligible_model" and sel_check.requires_manual_action:
            return False

    owner = worker_id or f"worker-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    job = db.fetch_due_job(worker_id=owner, lease_seconds=lease_seconds)
    if not job:
        return False

    job_id = int(job["id"])
    post_id = str(job["post_id"])
    attempts = int(job["attempts"])
    max_attempts = int(job["max_attempts"])
    lease = JobLeaseContext(
        job_id=job_id,
        post_id=post_id,
        worker_id=owner,
        claim_token=str(job.get("claim_token") or ""),
        claim_generation=int(job.get("claim_generation") or 0),
    )
    log = get_stage_logger("queue_worker", post_id=post_id)

    heartbeat_stop, hb_thread = start_lease_heartbeat(db, lease, lease_seconds=lease_seconds)

    try:
        if analysis_fn is None:
            run_post_analysis(db, settings, router, post_id, job_lease=lease)
        else:
            sig = inspect.signature(analysis_fn)
            if "job_lease" in sig.parameters:
                analysis_fn(db, settings, router, post_id, job_lease=lease)
            else:
                analysis_fn(db, settings, router, post_id)

        committed = db.complete_job(
            job_id,
            claim_token=lease.claim_token,
            claim_generation=lease.claim_generation,
        )
        if not committed:
            log.warning(
                "Aborted job completion: stale or lost lease ownership",
                extra={"job_id": job_id, "worker_id": owner, "claim_generation": lease.claim_generation},
            )
            return False
        log.info("Job completed", extra={"job_id": job_id, "attempts": attempts, "worker_id": owner})
        return True
    except StaleLeaseError as exc:
        log.warning(
            "Stopped stale worker after lease ownership loss",
            extra={"job_id": job_id, "worker_id": owner, "error": str(exc)},
        )
        return False
    except (PrivacyRevokedMidRunError, StaleEvidenceMidRunError, DependencyPrivacyRevokedError) as exc:
        safe_error = sanitize_error_message(
            f"{type(exc).__name__}: {exc}",
            [settings.gemini_api_key, settings.api_token],
        )
        _handle_failure(
            db,
            settings,
            post_id,
            job_id,
            attempts,
            max_attempts,
            60.0,
            safe_error,
            log,
            is_quota_deferral=True,
            error_category=getattr(exc, "error_category", None) or "privacy_revoked",
            lease=lease,
        )
        return True
    except AnalysisDispatchBlockedError as exc:
        retry_after = exc.retry_after if exc.retry_after is not None else 60.0
        safe_error = sanitize_error_message(f"{type(exc).__name__}: {exc}", [settings.gemini_api_key, settings.api_token])
        _handle_failure(
            db,
            settings,
            post_id,
            job_id,
            attempts,
            max_attempts,
            float(retry_after),
            safe_error,
            log,
            is_quota_deferral=True,
            error_category=exc.error_category or exc.state,
            lease=lease,
        )
        return True
    except Exception as exc:
        failure = classify_provider_failure(exc)
        category = str(failure["category"])
        retry_after = failure["retry_after_seconds"]
        is_quota_deferral = bool(failure["is_quota_deferral"])
        if settings.gemini_adaptive_routing_enabled and category in (
            "rate_limit",
            "daily_quota_exhausted",
            "quota_exhausted",
            "budget_exceeded",
            "no_eligible_model",
        ):
            is_quota_deferral = True

        if category in ("daily_quota_exhausted", "quota_exhausted") and retry_after is not None:
            delay = float(retry_after)
        elif category == "budget_exceeded":
            delay = max(300.0, compute_backoff_seconds(attempts, settings.queue_base_backoff_seconds))
        elif category in ("auth_error", "billing_or_permission", "model_invalid", "no_eligible_model"):
            delay = 3600.0
        else:
            delay = compute_backoff_seconds(attempts, settings.queue_base_backoff_seconds, retry_after=retry_after)

        suspends = bool(failure["suspends_provider"])
        if category == "no_eligible_model":
            suspends = True
        if primary_provider == "mock" and category not in (
            "daily_quota_exhausted",
            "quota_exhausted",
            "auth_error",
            "billing_or_permission",
            "model_invalid",
        ):
            suspends = False
        if settings.llm_provider == "auto" and settings.ollama_fallback_enabled and settings.ollama_enabled:
            suspends = False
        if settings.gemini_adaptive_routing_enabled and failure["scope"] == "model":
            suspends = False

        safe_error = sanitize_error_message(
            f"{type(exc).__name__}: {exc}",
            [settings.gemini_api_key, settings.api_token],
        )

        if suspends:
            suspended_until = (
                None
                if failure["requires_manual_action"]
                else (datetime.now(timezone.utc) + timedelta(seconds=max(1.0, float(delay)))).isoformat()
            )
            db.upsert_provider_suspension(
                provider=primary_provider,
                scope=str(failure["scope"] or "provider"),
                model=(primary_model or "") if failure["scope"] == "model" else "",
                error_category=category,
                reason=safe_error,
                retry_after_seconds=retry_after,
                suspended_until=suspended_until,
                requires_manual_action=bool(failure["requires_manual_action"]),
            )

        _handle_failure(
            db,
            settings,
            post_id,
            job_id,
            attempts,
            max_attempts,
            delay,
            safe_error,
            log,
            is_quota_deferral=is_quota_deferral,
            error_category=category,
            lease=lease,
        )
        return True
    finally:
        heartbeat_stop.set()
        hb_thread.join(timeout=1.0)


def _handle_failure(
    db: Database,
    settings: Settings,
    post_id: str,
    job_id: int,
    attempts: int,
    max_attempts: int,
    delay_seconds: float,
    error_msg: str,
    log,
    *,
    is_quota_deferral: bool = False,
    error_category: str | None = None,
    lease: JobLeaseContext | None = None,
) -> None:
    safe_error = sanitize_error_message(error_msg, [settings.gemini_api_key, settings.api_token])
    exhausted = False if is_quota_deferral else (attempts >= max_attempts)
    next_run = (datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)).isoformat()
    claim_tok = lease.claim_token if lease is not None else None
    claim_gen = lease.claim_generation if lease is not None else None
    updated = db.reschedule_job(
        job_id,
        next_run,
        safe_error,
        failed_permanently=exhausted,
        is_quota_deferral=is_quota_deferral,
        error_category=error_category,
        claim_token=claim_tok,
        claim_generation=claim_gen,
    )
    if not updated:
        log.warning(
            "Skipped reschedule/failure write because lease ownership was lost",
            extra={"job_id": job_id, "claim_generation": claim_gen},
        )
        return
    try:
        db.preserve_previous_analysis_on_failure(post_id, safe_error, final_failure=exhausted)
    except StaleLeaseError:
        return
    log.warning(
        "Job deferred (quota/provider containment)" if is_quota_deferral else ("Job failed; rescheduled" if not exhausted else "Job permanently failed"),
        extra={
            "job_id": job_id,
            "attempts": attempts,
            "max_attempts": max_attempts,
            "delay_seconds": delay_seconds,
            "error_category": error_category,
            "quota_deferral": is_quota_deferral,
            "error": safe_error,
        },
    )


class QueueWorker:
    """Background daemon thread polling SQLite analysis_jobs."""

    def __init__(self, db: Database, settings: Settings, router: ProviderRouter, *, lease_seconds: int = 300) -> None:
        self.db = db
        self.settings = settings
        self.router = router
        self.lease_seconds = lease_seconds
        self.worker_id = f"worker-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        log = get_stage_logger("queue_worker")
        if not self.settings.enable_background_worker:
            log.info("Background worker start skipped due to ENABLE_BACKGROUND_WORKER=false")
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="analysis-queue-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _loop(self) -> None:
        log = get_stage_logger("queue_worker")
        log.info("Background queue worker started", extra={"worker_id": self.worker_id})
        while not self._stop_event.is_set():
            try:
                worked = process_one_job(
                    self.db,
                    self.settings,
                    self.router,
                    worker_id=self.worker_id,
                    lease_seconds=self.lease_seconds,
                    respect_worker_enabled=True,
                )
                if not worked:
                    self._stop_event.wait(self.settings.queue_poll_interval_seconds)
            except Exception as exc:
                log.warning("Unexpected worker loop error", extra={"error": str(exc)})
                self._stop_event.wait(self.settings.queue_poll_interval_seconds)
        log.info("Background queue worker stopped", extra={"worker_id": self.worker_id})
