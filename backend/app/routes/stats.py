"""Budget, daily cap, and queue statistics endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.budget import get_budget_status, serialize_budget_status

router = APIRouter(prefix="/stats", tags=["stats"])


@router.get("")
def get_stats(request: Request) -> dict:
    db = request.app.state.db
    settings = request.app.state.settings
    budget = get_budget_status(db, settings)
    payload = serialize_budget_status(budget)
    payload["queue_depth"] = db.queue_depth()
    payload["recent_jobs"] = db.list_jobs(limit=20)
    return payload
