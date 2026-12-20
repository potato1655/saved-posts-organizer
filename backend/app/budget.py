"""Monthly cloud budget cap, provider-scoped usage telemetry, and daily move cap helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.db import Database
from app.providers.base import BudgetExceededError

CLOUD_LLM_PROVIDERS: tuple[str, ...] = ("gemini",)
LOCAL_LLM_PROVIDERS: tuple[str, ...] = ("ollama",)
MOCK_LLM_PROVIDERS: tuple[str, ...] = ("mock",)


def is_cloud_llm_provider(provider: str | None) -> bool:
    return (provider or "").strip().lower() in CLOUD_LLM_PROVIDERS


@dataclass
class BudgetStatus:
    # Monthly LLM limits and consumption apply strictly to cloud providers (Gemini).
    monthly_requests_used: int
    monthly_request_budget: int
    monthly_tokens_used: int
    monthly_token_budget: int
    daily_moves_used: int
    daily_move_cap: int
    local_requests_used: int = 0
    local_tokens_used: int = 0
    mock_requests_used: int = 0
    mock_tokens_used: int = 0
    total_llm_requests_used: int = 0
    total_llm_tokens_used: int = 0
    budget_scope: str = "cloud_gemini"
    provider_usage_breakdown: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def llm_budget_remaining(self) -> bool:
        return (
            self.monthly_requests_used < self.monthly_request_budget
            and self.monthly_tokens_used < self.monthly_token_budget
        )

    @property
    def move_cap_remaining(self) -> bool:
        return self.daily_moves_used < self.daily_move_cap

    @property
    def monthly_requests_remaining(self) -> int:
        return max(0, self.monthly_request_budget - self.monthly_requests_used)

    @property
    def monthly_tokens_remaining(self) -> int:
        return max(0, self.monthly_token_budget - self.monthly_tokens_used)

    @property
    def request_pct(self) -> float:
        if self.monthly_request_budget <= 0:
            return 100.0
        return round((self.monthly_requests_used / self.monthly_request_budget) * 100, 1)

    @property
    def token_pct(self) -> float:
        if self.monthly_token_budget <= 0:
            return 100.0
        return round((self.monthly_tokens_used / self.monthly_token_budget) * 100, 1)

    @property
    def budget_warning(self) -> str | None:
        if not self.llm_budget_remaining:
            return "exceeded"
        if self.request_pct >= 80.0 or self.token_pct >= 80.0:
            return "approaching_limit"
        return None


def get_budget_status(db: Database, settings: Settings) -> BudgetStatus:
    breakdown = db.get_monthly_usage_by_provider()
    by_provider = breakdown["by_provider"]

    cloud_reqs = sum(int((by_provider.get(p) or {}).get("requests", 0)) for p in CLOUD_LLM_PROVIDERS)
    cloud_toks = sum(int((by_provider.get(p) or {}).get("tokens", 0)) for p in CLOUD_LLM_PROVIDERS)
    pending_cloud = db.get_unrecorded_cloud_reservation_usage(breakdown.get("month_key"))
    cloud_reqs += int(pending_cloud.get("requests", 0))
    cloud_toks += int(pending_cloud.get("tokens", 0))
    local_reqs = sum(int((by_provider.get(p) or {}).get("requests", 0)) for p in LOCAL_LLM_PROVIDERS)
    local_toks = sum(int((by_provider.get(p) or {}).get("tokens", 0)) for p in LOCAL_LLM_PROVIDERS)
    mock_reqs = sum(int((by_provider.get(p) or {}).get("requests", 0)) for p in MOCK_LLM_PROVIDERS)
    mock_toks = sum(int((by_provider.get(p) or {}).get("tokens", 0)) for p in MOCK_LLM_PROVIDERS)
    total = breakdown["total"]
    daily_moves = db.get_daily_moves_count()

    return BudgetStatus(
        monthly_requests_used=cloud_reqs,
        monthly_request_budget=settings.monthly_request_budget,
        monthly_tokens_used=cloud_toks,
        monthly_token_budget=settings.monthly_token_budget,
        daily_moves_used=daily_moves,
        daily_move_cap=settings.daily_move_cap,
        local_requests_used=local_reqs,
        local_tokens_used=local_toks,
        mock_requests_used=mock_reqs,
        mock_tokens_used=mock_toks,
        total_llm_requests_used=int(total["requests"]),
        total_llm_tokens_used=int(total["tokens"]),
        budget_scope="cloud_gemini",
        provider_usage_breakdown=by_provider,
    )


def serialize_budget_status(status: BudgetStatus) -> dict[str, Any]:
    """Canonical budget payload shared by /stats and /dashboard/api/summary."""
    return {
        "budget_scope": status.budget_scope,
        "monthly_requests_used": status.monthly_requests_used,
        "monthly_request_budget": status.monthly_request_budget,
        "monthly_requests_remaining": status.monthly_requests_remaining,
        "monthly_tokens_used": status.monthly_tokens_used,
        "monthly_token_budget": status.monthly_token_budget,
        "monthly_tokens_remaining": status.monthly_tokens_remaining,
        "llm_budget_remaining": status.llm_budget_remaining,
        "request_pct": status.request_pct,
        "token_pct": status.token_pct,
        "budget_warning": status.budget_warning,
        "local_requests_used": status.local_requests_used,
        "local_tokens_used": status.local_tokens_used,
        "mock_requests_used": status.mock_requests_used,
        "mock_tokens_used": status.mock_tokens_used,
        "total_llm_requests_used": status.total_llm_requests_used,
        "total_llm_tokens_used": status.total_llm_tokens_used,
        "provider_usage_breakdown": status.provider_usage_breakdown,
        "daily_moves_used": status.daily_moves_used,
        "daily_move_cap": status.daily_move_cap,
        "move_cap_remaining": status.move_cap_remaining,
    }


def ensure_llm_budget(
    db: Database,
    settings: Settings,
    *,
    target_provider: str | None = None,
) -> None:
    """
    Enforces the monthly request/token cap for cloud generation (Gemini).
    Local Ollama and offline mock telemetry do not consume or block on cloud budget.
    """
    if target_provider is not None and not is_cloud_llm_provider(target_provider):
        return
    status = get_budget_status(db, settings)
    if not status.llm_budget_remaining:
        raise BudgetExceededError(
            f"Monthly cloud AI (Gemini) budget reached (requests={status.monthly_requests_used}/{status.monthly_request_budget}, "
            f"tokens={status.monthly_tokens_used}/{status.monthly_token_budget})."
        )
