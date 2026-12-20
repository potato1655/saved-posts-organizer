"""Centralized analysis authorization, containment state evaluation, and provider suspension checks."""

from __future__ import annotations

from typing import Any

from app.config import Settings
from app.db import Database
from app.logging_setup import get_stage_logger
from app.providers.base import ProviderError


class AnalysisDispatchBlockedError(ProviderError):
    """Raised whenever analysis or LLM dispatch is blocked by worker_disabled, pause, or suspension."""

    def __init__(
        self,
        message: str,
        *,
        state: str,
        processing: dict[str, Any],
        error_category: str | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=409,
            error_category=error_category or state,
            requires_manual_action=bool((processing.get("blocking_suspension") or {}).get("requires_manual_action", False)),
            retry_after=(processing.get("blocking_suspension") or {}).get("retry_after_seconds"),
        )
        self.state = state
        self.processing = processing


def effective_primary_provider(settings: Settings) -> tuple[str, str | None]:
    mode = (settings.llm_provider or "gemini").strip().lower()
    if mode == "mock":
        return "mock", None
    if settings.local_only_mode or mode == "ollama":
        return ("ollama", settings.ollama_text_model) if settings.ollama_enabled else ("none", None)
    return "gemini", settings.gemini_model


def evaluate_analysis_dispatch(
    db: Database,
    settings: Settings,
    *,
    target_provider: str | None = None,
    target_model: str | None = None,
    now_iso: str | None = None,
    read_only: bool = False,
) -> dict[str, Any]:
    """
    Computes authoritative analysis processing & dispatch authorization state distinguishing:
      - worker_disabled (ENABLE_BACKGROUND_WORKER=false hard override)
      - manually_paused (persisted dashboard Pause Analysis state)
      - provider_suspended (persisted quota/auth/config suspension)
      - normal
    """
    control = db.get_worker_control_state()
    primary_provider, primary_model = effective_primary_provider(settings)
    check_provider = (target_provider or primary_provider).strip().lower()
    check_model = target_model if target_model is not None else (primary_model if check_provider == primary_provider else None)

    active_suspensions = db.list_active_provider_suspensions(now_iso=now_iso, read_only=read_only)
    blocking = None
    if check_provider not in ("mock", "none"):
        # If targeting auto/gemini while Ollama fallback is explicitly enabled, do not block pipeline globally
        if target_provider is None and settings.llm_provider == "auto" and settings.ollama_fallback_enabled and settings.ollama_enabled:
            blocking = None
        else:
            blocking = db.get_blocking_suspension(check_provider, model=check_model, now_iso=now_iso, read_only=read_only)
    if blocking is None and check_provider == "gemini":
        blocking = db.get_blocking_suspension("gemini", model=settings.gemini_model, now_iso=now_iso, read_only=read_only)

    if not settings.enable_background_worker:
        return {
            "state": "worker_disabled",
            "label": "Worker Disabled (ENV Override)",
            "dispatch_allowed": False,
            "hard_override": True,
            "reason": "ENABLE_BACKGROUND_WORKER=false overrides all analysis dispatches and persisted resume state.",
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


def ensure_analysis_dispatch_allowed(
    db: Database,
    settings: Settings,
    *,
    operation: str = "analysis",
    target_provider: str | None = None,
    target_model: str | None = None,
) -> dict[str, Any]:
    """
    Enforces centralized containment before any pipeline execution, debug replay,
    fixture analysis, fact-checking, or provider generation call.
    """
    info = evaluate_analysis_dispatch(
        db,
        settings,
        target_provider=target_provider,
        target_model=target_model,
    )
    if not info["dispatch_allowed"]:
        log = get_stage_logger("containment")
        log.info(
            "Blocked analysis dispatch due to active containment policy",
            extra={"operation": operation, "state": info["state"]},
        )
        raise AnalysisDispatchBlockedError(
            f"Analysis dispatch blocked ({info['label']}): {info['reason']}",
            state=str(info["state"]),
            processing=info,
        )
    return info
