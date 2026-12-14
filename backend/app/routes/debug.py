"""Debug endpoints: inspect intermediate outputs for one post, replay analysis, and load fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app.config import BACKEND_DIR
from app.containment import AnalysisDispatchBlockedError, ensure_analysis_dispatch_allowed
from app.db import AnalysisOwnershipConflictError, StaleLeaseError
from app.models import PostCaptureRequest
from app.pipeline.runner import run_post_analysis, run_post_analysis_batch
from app.providers.router import ProviderRouter

router = APIRouter(prefix="/debug", tags=["debug"])


def _read_debug_dir(debug_dir: Path) -> dict[str, Any]:
    if not debug_dir.exists():
        return {}
    artifacts: dict[str, Any] = {}
    for file_path in sorted(debug_dir.iterdir()):
        if not file_path.is_file():
            continue
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        if file_path.suffix == ".json":
            try:
                artifacts[file_path.name] = json.loads(raw)
            except json.JSONDecodeError:
                artifacts[file_path.name] = raw
        else:
            artifacts[file_path.name] = raw
    return artifacts


@router.get("/post/{post_id}")
def debug_post(post_id: str, request: Request) -> dict[str, Any]:
    """Returns full stored post record, jobs, correction history, and saved debug intermediate artifacts."""
    db = request.app.state.db
    settings = request.app.state.settings
    post = db.get_post(post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")

    debug_dir = settings.resolve_path(settings.debug_output_dir) / post_id
    jobs = db.get_post_jobs(post_id, limit=50)
    return {
        "post": post,
        "jobs": jobs,
        "debug_dir": str(debug_dir),
        "artifacts": _read_debug_dir(debug_dir),
    }


@router.post("/replay/{post_id}")
def debug_replay_post(post_id: str, request: Request) -> Any:
    """Synchronously replays the analysis pipeline for a single post if containment policy permits."""
    db = request.app.state.db
    settings = request.app.state.settings
    if not db.get_post(post_id):
        raise HTTPException(status_code=404, detail="Post not found")

    try:
        ensure_analysis_dispatch_allowed(db, settings, operation="debug_replay")
        router_inst = ProviderRouter(settings=settings, db=db)
        run_post_analysis(db, settings, router_inst, post_id, direct_job_type="reanalyze")
    except AnalysisDispatchBlockedError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
                "code": "analysis_dispatch_blocked",
                "state": exc.state,
                "processing": exc.processing,
            },
        )
    except AnalysisOwnershipConflictError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
                "code": "analysis_in_progress",
                "post_id": exc.post_id,
                "conflicting_job_id": exc.job_id,
            },
        )
    except StaleLeaseError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
                "code": "analysis_lease_conflict",
                "post_id": post_id,
            },
        )
    return debug_post(post_id, request)


@router.post("/fixtures/load")
def load_sample_fixtures(request: Request, analyze: bool = False) -> Any:
    """Loads sample fixture posts from backend/fixtures/sample_posts.json without hitting Instagram."""
    db = request.app.state.db
    settings = request.app.state.settings
    fixture_path = BACKEND_DIR / "fixtures" / "sample_posts.json"
    if not fixture_path.exists():
        raise HTTPException(status_code=404, detail="Fixture file not found")

    if analyze:
        try:
            ensure_analysis_dispatch_allowed(db, settings, operation="debug_fixtures_analyze")
        except AnalysisDispatchBlockedError as exc:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": str(exc),
                    "code": "analysis_dispatch_blocked",
                    "state": exc.state,
                    "processing": exc.processing,
                },
            )

    items = json.loads(fixture_path.read_text(encoding="utf-8"))
    router_inst = ProviderRouter(settings=settings, db=db)
    loaded_ids: list[str] = []
    for item in items:
        payload = PostCaptureRequest(**item)
        post, _ = db.upsert_captured_post(payload)
        loaded_ids.append(post["id"])

    if analyze:
        try:
            run_post_analysis_batch(db, settings, router_inst, loaded_ids, job_type="fixture_analysis")
        except AnalysisDispatchBlockedError as exc:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": str(exc),
                    "code": "analysis_dispatch_blocked",
                    "state": exc.state,
                    "processing": exc.processing,
                    "loaded_before_block": loaded_ids,
                },
            )
        except AnalysisOwnershipConflictError as exc:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": str(exc),
                    "code": "analysis_in_progress",
                    "post_id": exc.post_id,
                    "conflicting_job_id": exc.job_id,
                },
            )
        except StaleLeaseError as exc:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": str(exc),
                    "code": "analysis_lease_conflict",
                },
            )
    else:
        for pid in loaded_ids:
            db.enqueue_job(pid, job_type="full_analysis", max_attempts=settings.queue_max_retries)

    return {"loaded": len(loaded_ids), "post_ids": loaded_ids, "analyzed": analyze}
