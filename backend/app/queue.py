"""Persistent SQLite-backed job queue worker with exponential backoff."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Callable

from app.config import Settings
from app.db import Database
from app.logging_setup import get_stage_logger
from app.pipeline.runner import run_post_analysis
from app.providers.base import BudgetExceededError, ProviderUnavailableError, RateLimitError, sanitize_error_message
from app.providers.router import ProviderRouter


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
    analysis_fn: Callable[[Database, Settings, ProviderRouter, str], dict] | None = None,
) -> bool:
    """Fetches and executes at most one due job. Returns True if a job was processed."""
    job = db.fetch_due_job()
    if not job:
        return False

    job_id = int(job["id"])
    post_id = str(job["post_id"])
    attempts = int(job["attempts"])
    max_attempts = int(job["max_attempts"])
    log = get_stage_logger("queue_worker", post_id=post_id)

    runner = analysis_fn or run_post_analysis
    try:
        runner(db, settings, router, post_id)
        db.complete_job(job_id)
        log.info("Job completed", extra={"job_id": job_id, "attempts": attempts})
        return True
    except RateLimitError as exc:
        delay = compute_backoff_seconds(attempts, settings.queue_base_backoff_seconds, retry_after=exc.retry_after)
        _handle_failure(db, settings, post_id, job_id, attempts, max_attempts, delay, f"RateLimitError: {exc}", log)
        return True
    except BudgetExceededError as exc:
        # Monthly cap reached: defer job without marking post permanently failed unless max_attempts exceeded
        delay = max(300.0, compute_backoff_seconds(attempts, settings.queue_base_backoff_seconds))
        _handle_failure(db, settings, post_id, job_id, attempts, max_attempts, delay, f"BudgetExceededError: {exc}", log)
        return True
    except ProviderUnavailableError as exc:
        delay = compute_backoff_seconds(attempts, settings.queue_base_backoff_seconds)
        _handle_failure(db, settings, post_id, job_id, attempts, max_attempts, delay, f"ProviderUnavailableError: {exc}", log)
        return True
    except Exception as exc:
        delay = compute_backoff_seconds(attempts, settings.queue_base_backoff_seconds)
        _handle_failure(db, settings, post_id, job_id, attempts, max_attempts, delay, f"{type(exc).__name__}: {exc}", log)
        return True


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
) -> None:
    safe_error = sanitize_error_message(error_msg, [settings.gemini_api_key, settings.api_token])
    exhausted = attempts >= max_attempts
    next_run = (datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)).isoformat()
    db.reschedule_job(job_id, next_run, safe_error, failed_permanently=exhausted)
    new_post_status = "failed" if exhausted else "pending_analysis"
    db.update_post_fields(post_id, {"status": new_post_status, "last_error": safe_error})
    log.warning(
        "Job failed; rescheduled" if not exhausted else "Job permanently failed",
        extra={
            "job_id": job_id,
            "attempts": attempts,
            "max_attempts": max_attempts,
            "delay_seconds": delay_seconds,
            "error": safe_error,
        },
    )


class QueueWorker:
    """Background daemon thread polling SQLite analysis_jobs."""

    def __init__(self, db: Database, settings: Settings, router: ProviderRouter) -> None:
        self.db = db
        self.settings = settings
        self.router = router
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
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
        log.info("Background queue worker started")
        while not self._stop_event.is_set():
            try:
                worked = process_one_job(self.db, self.settings, self.router)
                if not worked:
                    self._stop_event.wait(self.settings.queue_poll_interval_seconds)
            except Exception as exc:
                log.warning("Unexpected worker loop error", extra={"error": str(exc)})
                self._stop_event.wait(self.settings.queue_poll_interval_seconds)
        log.info("Background queue worker stopped")
