"""Persistent SQLite-backed job queue worker with exponential backoff."""

from __future__ import annotations

import os
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from app.config import Settings
from app.db import Database
from app.logging_setup import get_stage_logger
from app.pipeline.runner import run_post_analysis
from app.providers.base import (
    BudgetExceededError,
    ProviderUnavailableError,
    RateLimitError,
    classify_provider_failure,
    sanitize_error_message,
)
from app.providers.router import ProviderRouter


def compute_backoff_seconds(attempts: int, base_seconds: float = 5.0, retry_after: float | None = None) -> float:
    exp = base_seconds * (2 ** max(0, attempts - 1))
    capped = min(exp, 900.0)
    if retry_after is not None:
        return max(capped, float(retry_after))
    return capped


def _effective_primary_provider(settings: Settings) -> tuple[str, str | None]:
    mode = (settings.llm_provider or "gemini").strip().lower()
    if mode == "mock":
        return "mock", None
    if settings.local_only_mode or mode == "ollama":
        return ("ollama", settings.ollama_text_model) if settings.ollama_enabled else ("none", None)
    return "gemini", settings.gemini_model


def get_effective_processing_state(
    db: Database,
    settings: Settings,
    *,
    now_iso: str | None = None,
) -> dict[str, Any]:
    """
    Computes authoritative worker processing state distinguishing:
      - worker_disabled (ENABLE_BACKGROUND_WORKER=false hard override)
      - manually_paused (persisted dashboard Pause Analysis state)
      - provider_suspended (persisted quota/auth/config suspension)
      - normal
    """
    control = db.get_worker_control_state()
    primary_provider, primary_model = _effective_primary_provider(settings)
    active_suspensions = db.list_active_provider_suspensions(now_iso=now_iso)
    blocking = None
    if primary_provider not in ("mock", "none"):
        # If auto mode has explicit Ollama fallback enabled, Gemini suspension doesn't block all work
        if not (settings.llm_provider == "auto" and settings.ollama_fallback_enabled and settings.ollama_enabled):
            blocking = db.get_blocking_suspension(primary_provider, model=primary_model, now_iso=now_iso)
    if blocking is None:
        blocking = db.get_blocking_suspension("gemini", model=settings.gemini_model, now_iso=now_iso) if primary_provider == "gemini" else None

    if not settings.enable_background_worker:
        return {
            "state": "worker_disabled",
            "label": "Worker Disabled (ENV Override)",
            "dispatch_allowed": False,
            "hard_override": True,
            "reason": "ENABLE_BACKGROUND_WORKER=false overrides persisted resume state.",
            "manual_paused": control["analysis_paused"],
            "pause_reason": control["pause_reason"],
            "paused_at": control["paused_at"],
            "blocking_suspension": blocking,
            "active_suspensions": active_suspensions,
        }

    if control["analysis_paused"]:
        return {
            "state": "manually_paused",
            "label": "Analysis Paused",
            "dispatch_allowed": False,
            "hard_override": False,
            "reason": control["pause_reason"] or "Paused by user",
            "manual_paused": True,
            "pause_reason": control["pause_reason"],
            "paused_at": control["paused_at"],
            "blocking_suspension": blocking,
            "active_suspensions": active_suspensions,
        }

    if blocking is not None:
        return {
            "state": "provider_suspended",
            "label": "Provider Suspended",
            "dispatch_allowed": False,
            "hard_override": False,
            "reason": blocking["reason"],
            "error_category": blocking["error_category"],
            "suspended_until": blocking["suspended_until"],
            "requires_manual_action": blocking["requires_manual_action"],
            "manual_paused": False,
            "pause_reason": None,
            "paused_at": None,
            "blocking_suspension": blocking,
            "active_suspensions": active_suspensions,
        }

    return {
        "state": "normal",
        "label": "Running Normally",
        "dispatch_allowed": True,
        "hard_override": False,
        "reason": None,
        "manual_paused": False,
        "pause_reason": None,
        "paused_at": None,
        "blocking_suspension": None,
        "active_suspensions": active_suspensions,
    }


def process_one_job(
    db: Database,
    settings: Settings,
    router: ProviderRouter,
    *,
    analysis_fn: Callable[[Database, Settings, ProviderRouter, str], dict] | None = None,
    worker_id: str | None = None,
    lease_seconds: int = 300,
    ignore_pause: bool = False,
    respect_worker_enabled: bool = False,
) -> bool:
    """
    Fetches and executes at most one due job.
    Returns True if a job was claimed and processed (or attempted), False if skipped/idle.
    """
    if respect_worker_enabled and not settings.enable_background_worker:
        return False

    if not ignore_pause and db.get_worker_control_state()["analysis_paused"]:
        return False

    primary_provider, primary_model = _effective_primary_provider(settings)
    if not (settings.llm_provider == "auto" and settings.ollama_fallback_enabled and settings.ollama_enabled):
        blocking = db.get_blocking_suspension(primary_provider, model=primary_model)
        if blocking is not None:
            return False

    owner = worker_id or f"worker-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    job = db.fetch_due_job(worker_id=owner, lease_seconds=lease_seconds)
    if not job:
        return False

    job_id = int(job["id"])
    post_id = str(job["post_id"])
    attempts = int(job["attempts"])
    max_attempts = int(job["max_attempts"])
    log = get_stage_logger("queue_worker", post_id=post_id)

    heartbeat_stop = threading.Event()

    def _heartbeat_loop() -> None:
        interval = max(10.0, float(lease_seconds) / 3.0)
        while not heartbeat_stop.wait(interval):
            try:
                if not db.renew_job_lease(job_id, owner, lease_seconds=lease_seconds):
                    break
            except Exception:
                break

    hb_thread = threading.Thread(target=_heartbeat_loop, name=f"lease-hb-{job_id}", daemon=True)
    hb_thread.start()

    runner = analysis_fn or run_post_analysis
    try:
        runner(db, settings, router, post_id)
        db.complete_job(job_id)
        log.info("Job completed", extra={"job_id": job_id, "attempts": attempts, "worker_id": owner})
        return True
    except Exception as exc:
        failure = classify_provider_failure(exc)
        category = str(failure["category"])
        retry_after = failure["retry_after_seconds"]
        is_quota_deferral = bool(failure["is_quota_deferral"])

        if category in ("daily_quota_exhausted", "quota_exhausted") and retry_after is not None:
            delay = float(retry_after)
        elif category == "budget_exceeded":
            delay = max(300.0, compute_backoff_seconds(attempts, settings.queue_base_backoff_seconds))
        elif category in ("auth_error", "billing_or_permission", "model_invalid"):
            delay = 3600.0
        else:
            delay = compute_backoff_seconds(attempts, settings.queue_base_backoff_seconds, retry_after=retry_after)

        suspends = bool(failure["suspends_provider"])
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
) -> None:
    safe_error = sanitize_error_message(error_msg, [settings.gemini_api_key, settings.api_token])
    exhausted = False if is_quota_deferral else (attempts >= max_attempts)
    next_run = (datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)).isoformat()
    db.reschedule_job(
        job_id,
        next_run,
        safe_error,
        failed_permanently=exhausted,
        is_quota_deferral=is_quota_deferral,
        error_category=error_category,
    )
    db.preserve_previous_analysis_on_failure(post_id, safe_error, final_failure=exhausted)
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
