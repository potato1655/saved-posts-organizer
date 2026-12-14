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
    cleaned = re.sub(r"([?&]key=)[^&\s'\"\\]+", r"\1[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(x-goog-api-key\s*[:=]\s*)\S+", r"\1[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"AIza[0-9A-Za-z_-]{16,}", "[REDACTED]", cleaned)
    return cleaned


class ProviderError(Exception):
    """Base error for LLM/vision providers."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_category: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_category = error_category


class RateLimitError(ProviderError):
    """Raised on HTTP 429 or quota exhaustion; triggers fallback or retry backoff."""

    def __init__(
        self,
        message: str,
        retry_after: float = 30.0,
        *,
        status_code: int | None = 429,
        error_category: str | None = "rate_limit",
    ) -> None:
        super().__init__(message, status_code=status_code, error_category=error_category)
        self.retry_after = retry_after


class ProviderUnavailableError(ProviderError):
    """Raised when a provider is unconfigured or unreachable."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_category: str | None = "unavailable",
    ) -> None:
        super().__init__(message, status_code=status_code, error_category=error_category)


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


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    tokens_used: int = 0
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
