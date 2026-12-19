"""Milestone 8 tests: retry queue backoff, stats endpoint, debug endpoints, and fixture loading."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.models import PostCaptureRequest
from app.providers.base import RateLimitError
from app.providers.router import ProviderRouter
from app.queue import process_one_job


def test_retry_queue_exponential_backoff_and_recovery(tmp_path):
    db = Database(tmp_path / "q.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "q.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        queue_max_retries=3,
        queue_base_backoff_seconds=2.0,
    )
    router = ProviderRouter(settings=settings, db=db)

    post, _ = db.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/RETRY1/", caption="Sourdough recipe test")
    )
    job_id = db.enqueue_job(post["id"], max_attempts=3)

    # First attempt hits RateLimitError -> rescheduled to retry_wait, post remains pending_analysis
    def fail_rate_limit(_db, _settings, _router, _post_id):
        raise RateLimitError("429 simulated", retry_after=10.0)

    assert process_one_job(db, settings, router, analysis_fn=fail_rate_limit) is True
    jobs = db.list_jobs()
    assert jobs[0]["id"] == job_id
    assert jobs[0]["status"] == "retry_wait"
    assert jobs[0]["attempts"] == 1
    assert db.get_post(post["id"])["status"] == "pending_analysis"

    # Make job due immediately to simulate time passing, then succeed
    past = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    with db.connect() as conn:
        conn.execute("UPDATE analysis_jobs SET next_run_at = ? WHERE id = ?", (past, job_id))

    assert process_one_job(db, settings, router) is True
    jobs_after = db.list_jobs()
    assert jobs_after[0]["status"] == "completed"
    assert db.get_post(post["id"])["status"] == "analyzed"


def test_retry_queue_marks_permanently_failed_after_max_attempts(tmp_path):
    db = Database(tmp_path / "q2.db")
    db.init_schema()
    settings = Settings(db_path=str(tmp_path / "q2.db"), llm_provider="mock", queue_max_retries=2)
    router = ProviderRouter(settings=settings, db=db)

    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/FAIL1/", caption="Test"))
    job_id = db.enqueue_job(post["id"], max_attempts=2)

    def always_fail(_db, _settings, _router, _post_id):
        raise RuntimeError("Boom")

    process_one_job(db, settings, router, analysis_fn=always_fail)
    with db.connect() as conn:
        conn.execute(
            "UPDATE analysis_jobs SET next_run_at = ? WHERE id = ?",
            ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(), job_id),
        )
    process_one_job(db, settings, router, analysis_fn=always_fail)

    assert db.list_jobs()[0]["status"] == "failed"
    assert db.get_post(post["id"])["status"] == "failed"


def test_stats_and_debug_endpoints_and_fixtures(tmp_path):
    settings = Settings(
        db_path=str(tmp_path / "app.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=True,
        queue_poll_interval_seconds=60.0,
        debug_mode=True,
        api_token="test-debug-token",
    )
    from app.main import create_app

    app = create_app(settings)
    with TestClient(app, headers={"Authorization": "Bearer test-debug-token"}) as client:
        loaded = client.post("/debug/fixtures/load", params={"analyze": True})
        assert loaded.status_code == 200
        body = loaded.json()
        assert body["loaded"] == 4
        assert body["analyzed"] is True

        first_id = body["post_ids"][0]
        second_id = body["post_ids"][1]
        third_id = body["post_ids"][2]
        fourth_id = body["post_ids"][3]

        dbg = client.get(f"/debug/post/{first_id}")
        assert dbg.status_code == 200
        dbg_json = dbg.json()
        assert dbg_json["post"]["id"] == first_id
        assert dbg_json["post"]["suggested_collection"] == "Recipes"
        assert dbg_json["post"]["signals_mismatch"] is False
        assert "reconcile_raw.json" in dbg_json["artifacts"]
        assert "pipeline_trace.json" in dbg_json["artifacts"]

        assert client.get(f"/posts/{second_id}").json()["signals_mismatch"] is True
        assert client.get(f"/posts/{third_id}").json()["suggested_collection"] == "Fitness"
        assert client.get(f"/posts/{fourth_id}").json()["status"] == "needs_review"

        replayed = client.post(f"/debug/replay/{first_id}")
        assert replayed.status_code == 200

        stats = client.get("/stats")
        assert stats.status_code == 200
        st = stats.json()
        assert st["budget_scope"] == "cloud_gemini"
        assert st["monthly_requests_used"] == 0
        assert st["mock_requests_used"] >= 1
        assert st["mock_tokens_used"] >= 1
        assert st["total_llm_requests_used"] >= 1
        assert st["llm_budget_remaining"] is True
