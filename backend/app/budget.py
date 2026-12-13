"""Monthly budget cap and daily move cap helpers."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.db import Database
from app.providers.base import BudgetExceededError


@dataclass
class BudgetStatus:
    monthly_requests_used: int
    monthly_request_budget: int
    monthly_tokens_used: int
    monthly_token_budget: int
    daily_moves_used: int
    daily_move_cap: int

    @property
    def llm_budget_remaining(self) -> bool:
        return (
            self.monthly_requests_used < self.monthly_request_budget
            and self.monthly_tokens_used < self.monthly_token_budget
        )

    @property
    def move_cap_remaining(self) -> bool:
        return self.daily_moves_used < self.daily_move_cap


def get_budget_status(db: Database, settings: Settings) -> BudgetStatus:
    monthly = db.get_monthly_usage()
    daily_moves = db.get_daily_moves_count()
    return BudgetStatus(
        monthly_requests_used=monthly["requests"],
        monthly_request_budget=settings.monthly_request_budget,
        monthly_tokens_used=monthly["tokens"],
        monthly_token_budget=settings.monthly_token_budget,
        daily_moves_used=daily_moves,
        daily_move_cap=settings.daily_move_cap,
    )


def ensure_llm_budget(db: Database, settings: Settings) -> None:
    status = get_budget_status(db, settings)
    if not status.llm_budget_remaining:
        raise BudgetExceededError(
            f"Monthly LLM budget reached (requests={status.monthly_requests_used}/{status.monthly_request_budget}, "
            f"tokens={status.monthly_tokens_used}/{status.monthly_token_budget})."
        )
