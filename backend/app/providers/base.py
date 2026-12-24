"""Abstract provider interface and shared exceptions."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


def sanitize_error_message(message: str, secrets: Iterable[str] = ()) -> str:
    """Redacts API keys, query keys, and bearer tokens before logging or persisting errors."""
    cleaned = str(message or "")
    for secret in secrets:
        s = (secret or "").strip()
        if len(s) >= 4:
            cleaned = cleaned.replace(s, "[REDACTED]")
    cleaned = re.sub(r"([?&]|\b)(?:key=)[^&\s'\"\\]+", lambda m: m.group(0).split("=", 1)[0] + "=[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(x-goog-api-key\s*[:=]\s*)\S+", r"\1[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"AIza[0-9A-Za-z_-]{12,}", "[REDACTED]", cleaned)
    return cleaned


VALID_USAGE_PROVENANCE = frozenset({"provider_reported", "partially_estimated", "estimated", "unknown"})


def normalize_usage_provenance(value: str | None) -> str:
    clean = str(value or "").strip().lower()
    return clean if clean in VALID_USAGE_PROVENANCE else "unknown"


class ProviderError(Exception):
    """Base error for LLM/vision providers."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_category: str | None = None,
        retry_after: float | None = None,
        requires_manual_action: bool = False,
        quota_metric: str | None = None,
        quota_metrics: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_category = error_category
        self.retry_after = retry_after
        self.requires_manual_action = requires_manual_action
        self.quota_metric = quota_metric
        self.quota_metrics = tuple(quota_metrics) if quota_metrics else ((quota_metric,) if quota_metric else ())


class RateLimitError(ProviderError):
    """Raised on HTTP 429 or quota exhaustion; triggers fallback or retry backoff."""

    def __init__(
        self,
        message: str,
        retry_after: float = 30.0,
        *,
        status_code: int | None = 429,
        error_category: str | None = "rate_limit",
        requires_manual_action: bool = False,
        quota_metric: str | None = None,
        quota_metrics: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_category=error_category,
            retry_after=retry_after,
            requires_manual_action=requires_manual_action,
            quota_metric=quota_metric,
            quota_metrics=quota_metrics,
        )


class ProviderUnavailableError(ProviderError):
    """Raised when a provider is unconfigured or unreachable."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_category: str | None = "unavailable",
        retry_after: float | None = None,
        requires_manual_action: bool = False,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_category=error_category,
            retry_after=retry_after,
            requires_manual_action=requires_manual_action,
        )


class BudgetExceededError(ProviderError):
    """Raised when the monthly token or request budget is exhausted."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_category: str | None = "budget_exceeded",
    ) -> None:
        super().__init__(message, status_code=status_code, error_category=error_category)


def estimate_input_tokens(
    prompt: str,
    system_prompt: str | None = None,
    image_paths: list[Path] | None = None,
) -> int:
    """
    Conservative local token estimate (~4 chars/token + ~258 tokens per image).
    Never performs network calls and is stored strictly as an estimate.
    """
    text_chars = len(prompt or "") + len(system_prompt or "")
    text_tokens = max(1, (text_chars + 3) // 4) if text_chars > 0 else 0
    image_tokens = len(image_paths or []) * 258
    return text_tokens + image_tokens


def classify_provider_exception(exc: Exception) -> tuple[str, int | None, float | None]:
    """Maps a provider exception into (error_category, http_status, retry_after_seconds)."""
    status_code = getattr(exc, "status_code", None)
    explicit_cat = getattr(exc, "error_category", None)
    retry_after = getattr(exc, "retry_after", None)
    if explicit_cat:
        return str(explicit_cat), status_code, float(retry_after) if retry_after is not None else None
    if isinstance(exc, BudgetExceededError):
        return "budget_exceeded", status_code, None
    if isinstance(exc, RateLimitError):
        return "rate_limit", status_code or 429, float(retry_after) if retry_after is not None else 30.0
    if isinstance(exc, ProviderUnavailableError):
        return "unavailable", status_code, None
    return "provider_error", status_code, None


QUOTA_DEFERRAL_CATEGORIES = frozenset(
    {
        "daily_quota_exhausted",
        "quota_exhausted",
        "budget_exceeded",
        "auth_error",
        "billing_or_permission",
        "model_invalid",
    }
)

SUSPENDING_CATEGORIES = frozenset(
    {
        "daily_quota_exhausted",
        "quota_exhausted",
        "rate_limit",
        "service_overload",
        "auth_error",
        "billing_or_permission",
        "model_invalid",
    }
)

MANUAL_ACTION_CATEGORIES = frozenset(
    {
        "auth_error",
        "billing_or_permission",
        "model_invalid",
    }
)


def classify_provider_failure(exc: Exception) -> dict[str, Any]:
    """
    Returns containment metadata for a provider or pipeline exception:
    distinguishes daily quota exhaustion, temporary rate limits, auth failures,
    configuration errors, network failures, and ordinary processing errors.
    """
    category, http_status, retry_after = classify_provider_exception(exc)
    is_manual = bool(getattr(exc, "requires_manual_action", False)) or (category in MANUAL_ACTION_CATEGORIES)
    if not isinstance(exc, ProviderError) and category == "provider_error":
        category = "processing_error"

    default_cooldown: float | None = None
    if retry_after is not None:
        default_cooldown = float(retry_after)
    elif category == "daily_quota_exhausted":
        default_cooldown = 3600.0
    elif category == "quota_exhausted":
        default_cooldown = 300.0
    elif category == "rate_limit":
        default_cooldown = 60.0
    elif category == "service_overload":
        default_cooldown = 60.0

    suspends_provider = category in SUSPENDING_CATEGORIES
    if category == "rate_limit" and retry_after is None:
        suspends_provider = False

    scope = "provider"
    if category in ("model_invalid",) or (
        category in ("daily_quota_exhausted", "rate_limit") and "PerModel" in str(getattr(exc, "quota_metric", "") or "")
    ):
        # Containment in Phase 2B.1 suspends dispatches affecting the active model/provider cleanly
        scope = "model" if category == "model_invalid" else "provider"

    return {
        "category": category,
        "http_status": http_status,
        "retry_after_seconds": default_cooldown,
        "is_quota_deferral": category in QUOTA_DEFERRAL_CATEGORIES,
        "suspends_provider": suspends_provider,
        "requires_manual_action": is_manual,
        "scope": scope,
    }


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    tokens_used: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    usage_is_estimated: bool = False
    usage_provenance: str = "unknown"
    returned_model: str | None = None
    parsed_json: dict[str, Any] | list[Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def extract_json_from_text(text: str) -> dict[str, Any] | list[Any] | None:
    """Best-effort extraction of JSON from LLM responses (handles ```json fences)."""
    cleaned = text.strip()
    if not cleaned:
        return None
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Try locating first { ... } or [ ... ]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


class LLMProvider(ABC):
    """Swappable interface for text + vision inference."""

    name: str = "base"

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        image_paths: list[Path] | None = None,
        expect_json: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Run text or multimodal generation."""
