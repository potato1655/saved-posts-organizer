"""Budget, daily cap, and queue statistics endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.budget import get_budget_status

router = APIRouter(prefix="/stats", tags=["stats"])


@router.get("")
def get_stats(request: Request) -> dict:
    db = request.app.state.db
    settings = request.app.state.settings
    budget = get_budget_status(db, settings)
    return {
        "monthly_requests_used": budget.monthly_requests_used,
        "monthly_request_budget": budget.monthly_request_budget,
        "monthly_tokens_used": budget.monthly_tokens_used,
        "monthly_token_budget": budget.monthly_token_budget,
        "llm_budget_remaining": budget.llm_budget_remaining,
        "daily_moves_used": budget.daily_moves_used,
        "daily_move_cap": budget.daily_move_cap,
        "move_cap_remaining": budget.move_cap_remaining,
        "queue_depth": db.queue_depth(),
        "recent_jobs": db.list_jobs(limit=20),
    }
