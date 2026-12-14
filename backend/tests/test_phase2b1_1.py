"""Phase 2B.1.1 corrective maintenance regression tests: universal containment, lease fencing, capture merge, factcheck semantics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import httpx
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.config import Settings
from app.containment import AnalysisDispatchBlockedError
from app.db import Database, JobLeaseContext, StaleLeaseError
from app.models import PostCaptureRequest
from app.pipeline.factcheck import run_fact_check_pass
from app.pipeline.runner import run_post_analysis
from app.providers.base import ProviderError, RateLimitError
from app.providers.gemini import GeminiProvider
from app.providers.mock import MockProvider
from app.providers.router import ProviderRouter
from app.queue import process_one_job


def _auth_client(app, token: str = "tok-2b11") -> TestClient:
    return TestClient(app, headers={"Authorization": f"Bearer {token}", "Host": "127.0.0.1:8765"})


def test_universal_analysis_containment_blocks_all_dispatch_paths(tmp_path: Path):
    from app.main import create_app

    # A: ENABLE_BACKGROUND_WORKER=false overrides everything even when analysis_paused=False
    db_file = tmp_path / "contain.db"
    settings_disabled = Settings(
        db_path=str(db_file),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=False,
        debug_mode=False,
        api_token="tok-2b11",
    )

    provider_calls = 0

    class CountingMock(MockProvider):
        def generate(self, prompt: str, **kwargs):
            nonlocal provider_calls
            provider_calls += 1
            return super().generate(prompt, **kwargs)

    app = create_app(settings_disabled)
    db: Database = app.state.db
    db.set_analysis_paused(False)  # Persisted resume must NOT override ENV disabled

    with _auth_client(app) as client:
        # Capture, read-only inspection, and dashboard access stay functional
        cap = client.post(
            "/posts/capture",
            json={"url": "https://www.instagram.com/p/CONT1/", "caption": "Public claim rose 40 percent in 2025."},
        )
        assert cap.status_code == 201
        post_id = cap.json()["id"]
        assert client.get(f"/debug/post/{post_id}").status_code == 200
        assert client.get("/dashboard/api/summary").json()["processing"]["state"] == "worker_disabled"

        # Fixture loading WITHOUT analyze=true succeeds
        load_no_ai = client.post("/debug/fixtures/load", params={"analyze": False})
        assert load_no_ai.status_code == 200
        assert load_no_ai.json()["analyzed"] is False

        # All analysis execution paths are blocked with explicit 409/error and 0 provider calls
        r_replay = client.post(f"/debug/replay/{post_id}")
        assert r_replay.status_code == 409
        assert r_replay.json()["code"] == "analysis_dispatch_blocked"
        assert r_replay.json()["state"] == "worker_disabled"

        r_fix = client.post("/debug/fixtures/load", params={"analyze": True})
        assert r_fix.status_code == 409
        assert r_fix.json()["state"] == "worker_disabled"

        # Queueing reanalysis reports blocked dispatch explicitly and runs 0 AI calls
        r_dash_re = client.post(f"/dashboard/api/posts/{post_id}/reanalyze")
        assert r_dash_re.status_code == 200
        assert r_dash_re.json()["dispatch_allowed"] is False
        assert r_dash_re.json()["processing_state"] == "worker_disabled"

        r_post_re = client.post(f"/posts/{post_id}/reanalyze")
        assert r_post_re.status_code == 200
        assert r_post_re.headers.get("X-Analysis-Dispatch-Allowed") == "false"

        counting_router = ProviderRouter(settings=settings_disabled, db=db, mock=CountingMock())
        with pytest.raises(AnalysisDispatchBlockedError):
            run_post_analysis(db, settings_disabled, counting_router, post_id)
        with pytest.raises(AnalysisDispatchBlockedError):
            run_fact_check_pass(counting_router, {"id": post_id}, ["GDP grew 12 percent in 2025."], search_fn=lambda _q: [])
        with pytest.raises(AnalysisDispatchBlockedError):
            counting_router.generate("Hello")
        assert process_one_job(db, settings_disabled, counting_router) is False
        assert provider_calls == 0

    # B: Enabled ENV, but manually paused -> blocks debug replay, fixtures, direct run, factcheck, router
    settings_enabled = settings_disabled.model_copy(update={"enable_background_worker": True, "queue_poll_interval_seconds": 60.0})
    app_en = create_app(settings_enabled)
    db_en: Database = app_en.state.db
    with _auth_client(app_en) as client2:
        assert client2.post("/dashboard/api/worker/pause", json={"reason": "Paused test"}).status_code == 200
        r_replay_paused = client2.post(f"/debug/replay/{post_id}")
        assert r_replay_paused.status_code == 409
        assert r_replay_paused.json()["state"] == "manually_paused"
        r_fix_paused = client2.post("/debug/fixtures/load", params={"analyze": True})
        assert r_fix_paused.status_code == 409
        paused_router = ProviderRouter(settings=settings_enabled, db=db_en, mock=CountingMock())
        with pytest.raises(AnalysisDispatchBlockedError):
            run_post_analysis(db_en, settings_enabled, paused_router, post_id)
        with pytest.raises(AnalysisDispatchBlockedError):
            paused_router.generate("Blocked while paused")
        assert provider_calls == 0

        # C: Resume, then inject pause mid-pipeline -> stops before reconcile/factcheck
        assert client2.post("/dashboard/api/worker/resume", json={}).status_code == 200
        mid_calls = {"vision": 0, "other": 0}

        class PauseMidRunMock(MockProvider):
            def generate(self, prompt: str, **kwargs):
                if kwargs.get("image_paths"):
                    mid_calls["vision"] += 1
                    db_en.set_analysis_paused(True, reason="Paused mid-flight")
                    return super().generate(prompt, **kwargs)
                mid_calls["other"] += 1
                return super().generate(prompt, **kwargs)

        # Attach an image asset so vision runs and pauses mid-pipeline before reconcile
        fixtures_dir = tmp_path / "img_fix"
        fixtures_dir.mkdir()
        img_p = fixtures_dir / "pic.jpg"
        Image.new("RGB", (32, 32), color=(50, 90, 140)).save(img_p, format="JPEG")
        settings_img = settings_enabled.model_copy(update={"trusted_local_media_roots": [str(fixtures_dir)]})
        p_img, _ = db_en.upsert_captured_post(
            PostCaptureRequest(
                url="https://www.instagram.com/p/MIDPAUSE/",
                media_type="image",
                media_urls=[{"url": str(img_p), "kind": "image", "index": 0}],
                caption="Test mid-pipeline pause",
            )
        )
        mid_router = ProviderRouter(settings=settings_img, db=db_en, mock=PauseMidRunMock())
        with pytest.raises(AnalysisDispatchBlockedError):
            run_post_analysis(db_en, settings_img, mid_router, p_img["id"], ocr_fn=lambda _p: "")
        assert mid_calls["vision"] == 1
        assert mid_calls["other"] == 0


def test_lease_ownership_fencing_blocks_stale_workers(tmp_path: Path):
    db = Database(tmp_path / "fencing.db")
    db.init_schema()
    settings = Settings(db_path=str(tmp_path / "fencing.db"), llm_provider="mock", embedding_backend="hash")
    router = ProviderRouter(settings=settings, db=db)

    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/FENCE1/", caption="Fence test"))
    job_id = db.enqueue_job(post["id"])

    # 1. Worker A claims job (gen=1)
    claim_a = db.fetch_due_job(worker_id="worker-A", lease_seconds=60)
    assert claim_a is not None
    tok_a = claim_a["claim_token"]
    gen_a = claim_a["claim_generation"]
    assert tok_a and gen_a == 1
    lease_a = JobLeaseContext(job_id=job_id, post_id=post["id"], worker_id="worker-A", claim_token=tok_a, claim_generation=gen_a)

    # 2. Lease expires; renewal by expired Worker A fails
    expired_iso = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
    with db.connect() as conn:
        conn.execute("UPDATE analysis_jobs SET lease_expires_at = ? WHERE id = ?", (expired_iso, job_id))
    assert db.renew_job_lease(job_id, "worker-A", lease_seconds=60, claim_token=tok_a, claim_generation=gen_a) is False
    assert db.complete_job(job_id, claim_token=tok_a, claim_generation=gen_a) is False

    # 3. Recovery requeues; Worker B claims job (gen=2)
    rec = db.recover_stale_running_jobs(dry_run=False)
    assert rec["recovered_count"] == 1
    claim_b = db.fetch_due_job(worker_id="worker-B", lease_seconds=300)
    assert claim_b is not None
    tok_b = claim_b["claim_token"]
    gen_b = claim_b["claim_generation"]
    assert tok_b != tok_a and gen_b == 2
    lease_b = JobLeaseContext(job_id=job_id, post_id=post["id"], worker_id="worker-B", claim_token=tok_b, claim_generation=gen_b)

    # 4. Stale Worker A cannot complete (with or without token), reschedule, defer, fail, checkpoint, or publish!
    assert db.complete_job(job_id) is False
    assert db.complete_job(job_id, claim_token=tok_a, claim_generation=gen_a) is False
    assert db.reschedule_job(job_id, datetime.now(timezone.utc).isoformat(), "stale retry", claim_token=tok_a, claim_generation=gen_a) is False
    assert db.reschedule_job(job_id, datetime.now(timezone.utc).isoformat(), "stale quota", is_quota_deferral=True, claim_token=tok_a) is False

    with pytest.raises(StaleLeaseError):
        db.upsert_stage_checkpoint(
            post_id=post["id"],
            stage_key="ocr",
            input_fingerprint="a",
            config_fingerprint="b",
            algorithm_version="1",
            status="completed",
            output={"text": "stale"},
            job_lease=lease_a,
        )
    with pytest.raises(StaleLeaseError):
        db.update_post_fields(post["id"], {"ai_summary": "STALE_OVERWRITE"}, job_lease=lease_a)
    with pytest.raises(StaleLeaseError):
        db.publish_analysis_atomically(post["id"], {"ai_summary": "STALE_PUBLISH", "status": "analyzed"}, job_lease=lease_a)
    with pytest.raises(StaleLeaseError):
        db.preserve_previous_analysis_on_failure(post["id"], "STALE_FAIL", final_failure=True, job_lease=lease_a)

    # Worker B's ownership & post remain completely intact
    cur_job = db.get_post_jobs(post["id"])[0]
    assert cur_job["status"] == "running"
    assert cur_job["worker_id"] == "worker-B"
    assert cur_job["claim_token"] == tok_b
    assert db.get_post(post["id"])["ai_summary"] is None

    # 5. Recovery race protection: recovery must NOT touch Worker B's active lease even if called concurrently
    race_rec = db.recover_stale_running_jobs(dry_run=False)
    assert race_rec["recovered_count"] == 0
    assert db.get_post_jobs(post["id"])[0]["claim_token"] == tok_b

    # 6. Worker B succeeds and finishes with valid lease_b; cooperative process_one_job handles mid-run steal
    run_post_analysis(db, settings, router, post["id"], job_lease=lease_b)
    assert db.complete_job(job_id, claim_token=tok_b, claim_generation=gen_b) is True
    assert db.get_post(post["id"])["status"] == "analyzed"

    # Cooperative abort test inside process_one_job when lease is stolen mid-run
    post2, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/FENCE2/", caption="Coop stop"))
    jid2 = db.enqueue_job(post2["id"])

    def steal_mid_run(_db, _settings, _router, _pid, job_lease=None):
        with _db.connect() as c:
            c.execute("UPDATE analysis_jobs SET claim_token = 'stolen-by-other', claim_generation = 99 WHERE id = ?", (jid2,))
        raise StaleLeaseError("Simulated steal")

    assert process_one_job(db, settings, router, analysis_fn=steal_mid_run) is False
    assert db.get_post_jobs(post2["id"])[0]["claim_token"] == "stolen-by-other"


def test_richer_capture_preservation_all_cases(tmp_path: Path):
    db = Database(tmp_path / "merge.db")
    db.init_schema()
    settings = Settings(db_path=str(tmp_path / "merge.db"), llm_provider="mock", embedding_backend="hash")
    router = ProviderRouter(settings=settings, db=db)

    def _imgs(prefix: str, count: int) -> list[dict]:
        return [{"url": f"https://scontent.cdninstagram.com/v/{prefix}_{i}.jpg?oe=111&oh=AAA", "kind": "image", "index": i} for i in range(count)]

    # 1. 2 -> 1 images, 3 -> 2 images, 5 -> 2 images
    for initial_n, recap_n in [(2, 1), (3, 2), (5, 2)]:
        p, _ = db.upsert_captured_post(
            PostCaptureRequest(
                url=f"https://www.instagram.com/p/DEC_{initial_n}_{recap_n}/",
                media_type="carousel",
                media_urls=_imgs(f"d{initial_n}", initial_n),
                source="detail",
            )
        )
        merged, _ = db.upsert_captured_post(
            PostCaptureRequest(
                url=f"https://www.instagram.com/p/DEC_{initial_n}_{recap_n}/",
                media_type="carousel" if recap_n > 1 else "image",
                media_urls=_imgs(f"d{initial_n}", recap_n),
                source="detail",
            )
        )
        assert len(merged["media_urls"]) == initial_n

    # 2. Equal-count different partial captures: do NOT blindly concatenate into 4; preserve existing 2
    p_eq, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/EQPART/",
            media_type="carousel",
            media_urls=_imgs("eq1", 2),
            source="detail",
        )
    )
    m_eq, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/EQPART/",
            media_type="carousel",
            media_urls=_imgs("eq2", 2),
            source="detail",
        )
    )
    assert len(m_eq["media_urls"]) == 2
    assert "eq1_0.jpg" in m_eq["media_urls"][0]["url"]

    # 3. Full carousel followed by saved_tab grid capture -> retains carousel
    p_car, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/CARGRID/",
            media_type="carousel",
            media_urls=_imgs("car", 4),
            source="detail",
        )
    )
    m_car, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/CARGRID/",
            media_type="image",
            media_urls=[{"url": "https://scontent.cdninstagram.com/s640/grid_crop.jpg", "kind": "image", "index": 0}],
            source="saved_tab",
        )
    )
    assert len(m_car["media_urls"]) == 4
    assert m_car["media_type"] == "carousel"

    # 4. Reel video followed by thumbnail -> retains Reel video
    p_reel, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/reel/RVID/",
            media_type="reel",
            media_urls=[{"url": "https://scontent.cdninstagram.com/v/reel.mp4?oe=1", "kind": "video", "index": 0}],
            source="detail",
        )
    )
    m_reel, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/reel/RVID/",
            media_type="image",
            media_urls=[{"url": "https://scontent.cdninstagram.com/v/thumb.jpg", "kind": "image", "index": 0}],
            source="save_click",
        )
    )
    assert m_reel["media_type"] == "reel"
    assert m_reel["media_urls"][0]["kind"] == "video"

    # 5. Partial & different comment subsets + truncated captions + improved complete recapture
    p_meta, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/META1/",
            caption="Short snippet...",
            media_type="image",
            media_urls=[{"url": "https://scontent.cdninstagram.com/v/thumb.jpg", "kind": "image", "index": 0}],
            top_comments=[{"author": "a", "text": "Comment 1", "likes": 1}, {"author": "b", "text": "Comment 2", "likes": 2}],
            source="saved_tab",
        )
    )
    m_meta, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/META1/",
            caption="Full detailed sourdough guide with 75 percent hydration and bulk fermentation schedule.",
            media_type="carousel",
            media_urls=_imgs("upgraded", 3),
            top_comments=[{"author": "b", "text": "Comment 2", "likes": 10}, {"author": "c", "text": "Comment 3", "likes": 5}],
            source="detail",
        )
    )
    assert m_meta["caption"].startswith("Full detailed sourdough guide")
    assert len(m_meta["media_urls"]) == 3
    assert len(m_meta["top_comments"]) == 3
    assert next(c for c in m_meta["top_comments"] if c["author"] == "b")["likes"] == 10

    # Later truncated caption from equivalent source must NOT overwrite full caption
    m_meta2, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/META1/",
            caption="Full detailed sourdough...",
            source="detail",
        )
    )
    assert m_meta2["caption"].startswith("Full detailed sourdough guide")

    # 6. Repeated identical capture & signed URL refresh must NOT invalidate media/reconcile checkpoints
    p_chk, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/STABLECK/",
            caption="Stable recipe post for checkpoint reuse check.",
            media_type="image",
            media_urls=[],
            top_comments=[{"author": "x", "text": "Nice!", "likes": 1}],
            source="detail",
        )
    )
    gen_calls = 0

    class CountingRouter(ProviderRouter):
        def generate(self, prompt: str, **kwargs):
            nonlocal gen_calls
            gen_calls += 1
            return super().generate(prompt, **kwargs)

    c_router = CountingRouter(settings=settings, db=db)
    run_post_analysis(db, settings, c_router, p_chk["id"])
    first_calls = gen_calls

    # Identical repeat capture -> reuses checkpoints cleanly (0 LLM calls)
    db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/STABLECK/",
            caption="Stable recipe post for checkpoint reuse check.",
            media_type="image",
            media_urls=[],
            top_comments=[{"author": "x", "text": "Nice!", "likes": 1}],
            source="detail",
        )
    )
    run_post_analysis(db, settings, c_router, p_chk["id"])
    assert gen_calls == first_calls


def test_factcheck_failure_semantics_and_containment(tmp_path: Path, caplog):
    db = Database(tmp_path / "fc_sem.db")
    db.init_schema()
    secret_key = "AIzaSySecretFactCheckKey999999999"
    settings = Settings(
        db_path=str(tmp_path / "fc_sem.db"),
        llm_provider="gemini",
        gemini_api_key=secret_key,
        gemini_model="gemini-3.8-flash",
        ollama_fallback_enabled=False,
        embedding_backend="hash",
    )

    claims = [
        "City transit ridership rose 40 percent in 2025.",
        "Solar power output doubled in the region in 2025.",
    ]
    sources_stub = lambda _q: [{"title": "Report", "url": "https://example.org/r", "snippet": "Report data 40 percent."}]

    # 1. HTTP 429 on first claim stops immediately (1 call) and propagates RateLimitError cleanly
    calls_429 = 0

    def handler_429(_req: httpx.Request) -> httpx.Response:
        nonlocal calls_429
        calls_429 += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "message": "Daily quota exceeded",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
                        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "600s"},
                    ],
                }
            },
        )

    router_429 = ProviderRouter(
        settings=settings,
        db=db,
        gemini=GeminiProvider(api_key=secret_key, client=httpx.Client(transport=httpx.MockTransport(handler_429))),
    )
    with caplog.at_level(logging.INFO):
        with pytest.raises(RateLimitError):
            run_fact_check_pass(router_429, {"id": "p-fc-1"}, claims, search_fn=sources_stub)
    assert calls_429 == 1
    assert secret_key not in caplog.text
    assert "Solar power output" not in caplog.text

    # 2. Invalid credentials on claim #1 propagates ProviderError(auth_error) & stops
    db_auth = Database(tmp_path / "fc_auth.db")
    db_auth.init_schema()
    calls_auth = 0

    def handler_auth(_req: httpx.Request) -> httpx.Response:
        nonlocal calls_auth
        calls_auth += 1
        return httpx.Response(400, json={"error": {"code": 400, "message": "API key not valid", "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}]}})

    router_auth = ProviderRouter(
        settings=settings.model_copy(update={"db_path": str(tmp_path / "fc_auth.db")}),
        db=db_auth,
        gemini=GeminiProvider(api_key=secret_key, client=httpx.Client(transport=httpx.MockTransport(handler_auth))),
    )
    with pytest.raises(ProviderError) as exc_auth:
        run_fact_check_pass(router_auth, {"id": "p-fc-auth"}, claims, search_fn=sources_stub)
    assert exc_auth.value.error_category == "auth_error"
    assert calls_auth == 1

    # 3. Malformed JSON responses: total failure -> status='failed'; partial failure -> status='partially_checked'
    db_mock = Database(tmp_path / "fc_mock.db")
    db_mock.init_schema()
    settings_mock = Settings(db_path=str(tmp_path / "fc_mock.db"), llm_provider="mock", embedding_backend="hash")

    class MalformedRouter(ProviderRouter):
        def __init__(self, fail_indices: set[int]):
            super().__init__(settings=settings_mock, db=db_mock)
            self.idx = -1
            self.fail_indices = fail_indices

        def generate(self, prompt: str, **kwargs):
            if kwargs.get("operation") == "factcheck_evaluation":
                self.idx += 1
                if self.idx in self.fail_indices:
                    from app.providers.base import LLMResponse

                    return LLMResponse(text="not json at all", provider="mock", model="mock", tokens_used=5, parsed_json=None)
            return super().generate(prompt, **kwargs)

    # All claims malformed -> failed (NEVER 'checked')
    res_all_bad, st_all_bad = run_fact_check_pass(MalformedRouter({0, 1}), {"id": "p-bad"}, claims, search_fn=sources_stub)
    assert st_all_bad == "failed"
    assert res_all_bad == []

    # 1 claim good, 1 claim malformed -> partially_checked
    res_part, st_part = run_fact_check_pass(MalformedRouter({1}), {"id": "p-part"}, claims, search_fn=sources_stub)
    assert st_part == "partially_checked"
    assert len(res_part) == 1

    # Search exception -> 'unavailable', whereas empty search results -> genuine 'checked' unverifiable
    res_s_err, st_s_err = run_fact_check_pass(
        ProviderRouter(settings=settings_mock, db=db_mock),
        {"id": "p-serr"},
        claims[:1],
        search_fn=lambda _q: (_ for _ in ()).throw(RuntimeError("search down")),
    )
    assert st_s_err == "unavailable"
    assert res_s_err == []

    res_empty, st_empty = run_fact_check_pass(
        ProviderRouter(settings=settings_mock, db=db_mock),
        {"id": "p-empty"},
        claims[:1],
        search_fn=lambda _q: [],
    )
    assert st_empty == "checked"
    assert res_empty[0]["verdict"] == "unverifiable"

    # 4. Pipeline does NOT cache failed/partially_checked checkpoints, preserves previous valid factcheck evidence,
    #    and invalidates legacy v1 factcheck checkpoints!
    post_p, _ = db_mock.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/FCREFRESH/", caption="City transit ridership rose 40 percent in 2025.")
    )
    good_fc_res = [{"claim": claims[0], "verdict": "supported", "explanation": "Report verified", "sources": [], "checked_at": "2026-01-01T00:00:00Z"}]
    db_mock.update_post_fields(post_p["id"], {"status": "analyzed", "ai_summary": "Prior", "analyzed_at": "2026-01-01T00:00:00Z", "fact_check_results": good_fc_res, "fact_check_status": "checked"})
    # Seed legacy v1 buggy checkpoint
    db_mock.upsert_stage_checkpoint(
        post_id=post_p["id"],
        stage_key="factcheck",
        input_fingerprint="any",
        config_fingerprint="any",
        algorithm_version="1",
        status="completed",
        output={"results": [], "status": "checked"},
    )
    db_mock.begin_reanalysis_snapshot(post_p["id"])
    # Run with failing factcheck -> invalidates v1 checkpoint, does NOT save failed checkpoint, preserves good_fc_res!
    reanalyzed = run_post_analysis(
        db_mock,
        settings_mock,
        ProviderRouter(settings=settings_mock, db=db_mock),
        post_p["id"],
        fact_checker_fn=lambda _p, _c: ([], "failed"),
        force_full_reanalysis=True,
    )
    assert reanalyzed["fact_check_results"] == good_fc_res
    assert reanalyzed["fact_check_status"] == "failed"
    cps_fc = db_mock.get_stage_checkpoints(post_p["id"])
    assert "factcheck" not in cps_fc or cps_fc["factcheck"]["algorithm_version"] != "1"


def test_regression_cross_job_dedup_and_post_jobs_beyond_100(tmp_path: Path):
    from app.main import create_app

    settings = Settings(
        db_path=str(tmp_path / "many.db"),
        llm_provider="mock",
        enable_background_worker=False,
        api_token="tok-2b11",
    )
    app = create_app(settings)
    db: Database = app.state.db

    # Old post + 120 newer unrelated posts & jobs
    target_post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/OLD_TARGET/", caption="Target"))
    j1 = db.enqueue_job(target_post["id"], job_type="full_analysis")
    j2 = db.enqueue_job(target_post["id"], job_type="reanalysis")
    assert j1 == j2

    for i in range(120):
        other, _ = db.upsert_captured_post(PostCaptureRequest(url=f"https://www.instagram.com/p/OTHER_{i}/", caption=f"Post {i}"))
        db.enqueue_job(other["id"], job_type="full_analysis")

    with _auth_client(app) as client:
        detail = client.get(f"/dashboard/api/posts/{target_post['id']}").json()
        assert len(detail["jobs"]) == 1
        assert detail["jobs"][0]["id"] == j1

        dbg = client.get(f"/debug/post/{target_post['id']}").json()
        assert len(dbg["jobs"]) == 1
        assert dbg["jobs"][0]["id"] == j1
