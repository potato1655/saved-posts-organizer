"""Abstract provider interface and shared exceptions."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ProviderError(Exception):
    """Base error for LLM/vision providers."""


class RateLimitError(ProviderError):
    """Raised on HTTP 429 or quota exhaustion; triggers fallback or retry backoff."""

    def __init__(self, message: str, retry_after: float = 30.0) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class ProviderUnavailableError(ProviderError):
    """Raised when a provider is unconfigured or unreachable."""


class BudgetExceededError(ProviderError):
    """Raised when the monthly token or request budget is exhausted."""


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
