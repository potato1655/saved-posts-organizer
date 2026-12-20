"""Phase 2B.1 tests: pause/resume, provider containment, leases/recovery, checkpoints, incremental reanalysis, and safe migrations."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import av
import httpx
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.config import Settings
from app.db import Database
from app.models import PostCaptureRequest
from app.pipeline.media import cache_media_items
from app.pipeline.runner import run_post_analysis
from app.providers.base import ProviderError, RateLimitError
from app.providers.gemini import GeminiProvider
from app.providers.router import ProviderRouter
from app.queue import QueueWorker, get_effective_processing_state, process_one_job


def _make_sample_video(path: Path, *, with_audio: bool = True, frame_count: int = 40, fps: int = 2) -> Path:
    container = av.open(str(path), mode="w")
    vstream = container.add_stream("mpeg4", rate=fps)
    vstream.width = 64
    vstream.height = 64
    vstream.pix_fmt = "yuv420p"
    if with_audio:
        astream = container.add_stream("mp2", rate=16000)
        astream.layout = "mono"
    for i in range(frame_count):
        img = Image.new("RGB", (64, 64), color=((i * 17) % 255, (i * 31) % 255, 200))
        vframe = av.VideoFrame.from_image(img)
        for pkt in vstream.encode(vframe):
            container.mux(pkt)
    for pkt in vstream.encode():
        container.mux(pkt)
    container.close()
    return path


def _make_sample_image(path: Path, color: tuple[int, int, int] = (40, 120, 200)) -> Path:
    img = Image.new("RGB", (64, 64), color=color)
    img.save(path, format="JPEG")
    return path


def _auth_client(app, token: str = "p2b1-token") -> TestClient:
    return TestClient(app, headers={"Authorization": f"Bearer {token}", "Host": "127.0.0.1:8765"})


def test_pause_resume_persists_across_restarts_capture_allowed_and_csrf_enforced(tmp_path: Path):
    db_file = tmp_path / "app.db"
    settings = Settings(
        db_path=str(db_file),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=True,
        api_token="p2b1-token",
    )
    from app.main import create_app

    # 1. Start app #1, obtain cookie session + CSRF, test CSRF enforcement, pause worker, capture post
    app1 = create_app(settings)
    with _auth_client(app1) as client:
        # Bootstrap cookie session so we can test CSRF
        boot = client.post(
            "/dashboard/auth/bootstrap",
            headers={"Authorization": "Bearer p2b1-token", "Origin": "http://127.0.0.1:8765"},
        )
        assert boot.status_code == 200
        b_tok = boot.json()["bootstrap_token"]
        exch = client.post(
            "/dashboard/auth/exchange",
            data={"bootstrap_token": b_tok},
            headers={"Origin": "http://127.0.0.1:8765", "Host": "127.0.0.1:8765", "Accept": "application/json"},
        )
        assert exch.status_code == 200
        sess_res = client.get("/dashboard/api/auth/session", headers={"Authorization": ""})
        csrf = sess_res.json()["csrf_token"]
        assert csrf

        # Cookie mutation without CSRF must be rejected cleanly
        bad_pause = client.post(
            "/dashboard/api/worker/pause",
            headers={"Authorization": "", "Origin": "http://127.0.0.1:8765"},
            json={"reason": "test"},
        )
        assert bad_pause.status_code == 403

        # Valid CSRF pause succeeds
        ok_pause = client.post(
            "/dashboard/api/worker/pause",
            headers={"Authorization": "", "X-CSRF-Token": csrf, "Origin": "http://127.0.0.1:8765"},
            json={"reason": "Maintenance window"},
        )
        assert ok_pause.status_code == 200
        assert ok_pause.json()["processing"]["state"] == "manually_paused"
        assert ok_pause.json()["processing"]["reason"] == "Maintenance window"

        # Capturing while paused still persists post & enqueues job
        cap = client.post(
            "/posts/capture",
            json={"url": "https://www.instagram.com/p/PAUSED1/", "caption": "Captured while paused"},
        )
        assert cap.status_code == 201
        post_id = cap.json()["id"]

    # 2. Simulate full restart with new Settings/Database/App instance
    app2 = create_app(settings)
    with _auth_client(app2) as client2:
        summary = client2.get("/dashboard/api/summary").json()
        assert summary["processing"]["state"] == "manually_paused"
        assert summary["processing"]["manual_paused"] is True
        assert summary["processing"]["reason"] == "Maintenance window"

        # Calling process_one_job directly must NOT dispatch while paused and must preserve attempts == 0
        router2 = ProviderRouter(settings=settings, db=app2.state.db)
        assert process_one_job(app2.state.db, settings, router2) is False
        post_jobs = app2.state.db.get_post_jobs(post_id)
        assert len(post_jobs) == 1
        assert post_jobs[0]["status"] == "queued"
        assert post_jobs[0]["attempts"] == 0

        # Resume via dashboard API -> worker processes cleanly
        res = client2.post("/dashboard/api/worker/resume", json={})
        assert res.status_code == 200
        assert res.json()["processing"]["state"] == "normal"

        assert process_one_job(app2.state.db, settings, router2) is True
        assert app2.state.db.get_post(post_id)["status"] == "analyzed"


def test_worker_disabled_hard_override_ignores_persisted_resume(tmp_path: Path):
    db_file = tmp_path / "override.db"
    settings = Settings(
        db_path=str(db_file),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=False,
        api_token="p2b1-token",
    )
    from app.main import create_app

    app = create_app(settings)
    with _auth_client(app) as client:
        assert app.state.worker._thread is None  # Worker never started
        # Persisted control explicitly resumed (`analysis_paused=False`), yet env override still reports disabled
        res = client.post("/dashboard/api/worker/resume", json={})
        assert res.status_code == 200
        proc = res.json()["processing"]
        assert proc["state"] == "worker_disabled"
        assert proc["hard_override"] is True
        assert proc["dispatch_allowed"] is False

        assert app.state.db.get_worker_control_state()["analysis_paused"] is False
        post, _ = app.state.db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/DIS1/", caption="x"))
        app.state.db.enqueue_job(post["id"])
        router = ProviderRouter(settings=settings, db=app.state.db)
        assert process_one_job(app.state.db, settings, router, respect_worker_enabled=True) is False


def test_daily_quota_exhaustion_suspends_across_unrelated_jobs_without_burning_attempts(tmp_path: Path):
    db = Database(tmp_path / "quota.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "quota.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="gemini",
        gemini_api_key="AIzaSyFakeSecretKeyValue1234567890",
        gemini_model="gemini-3.8-flash",
        ollama_fallback_enabled=False,
        embedding_backend="hash",
        queue_max_retries=5,
    )

    gemini_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "message": "Quota exceeded for quota metric 'Generate Requests' and limit 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'.",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [
                                {
                                    "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                                    "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                                    "quotaValue": "20",
                                }
                            ],
                        },
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "64334s",
                        },
                    ],
                }
            },
        )

    gemini = GeminiProvider(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    router = ProviderRouter(settings=settings, db=db, gemini=gemini)

    post_ids = []
    for i in range(3):
        p, _ = db.upsert_captured_post(
            PostCaptureRequest(url=f"https://www.instagram.com/p/QTEST{i}/", caption=f"Post {i}")
        )
        db.enqueue_job(p["id"], max_attempts=5)
        post_ids.append(p["id"])

    # Processing all 3 queued jobs sequentially must hit Gemini ONCE and defer cleanly without hammering p2 or p3
    assert process_one_job(db, settings, router) is True
    assert process_one_job(db, settings, router) is False
    assert process_one_job(db, settings, router) is False
    assert gemini_calls == 1

    # Job 1 must be in retry_wait with attempts == 0 and deferrals_count == 1 (quota deferral did not burn attempts!)
    job1 = db.get_post_jobs(post_ids[0])[0]
    assert job1["status"] == "retry_wait"
    assert job1["attempts"] == 0
    assert job1["deferrals_count"] == 1
    assert job1["last_error_category"] == "daily_quota_exhausted"
    assert settings.gemini_api_key not in (job1["last_error"] or "")

    # Jobs 2 and 3 stayed untouched in queued with 0 attempts
    for pid in post_ids[1:]:
        j = db.get_post_jobs(pid)[0]
        assert j["status"] == "queued"
        assert j["attempts"] == 0

    proc = get_effective_processing_state(db, settings)
    assert proc["state"] == "provider_suspended"
    assert proc["blocking_suspension"]["error_category"] == "daily_quota_exhausted"
    assert proc["blocking_suspension"]["requires_manual_action"] is False
    assert proc["blocking_suspension"]["suspended_until"] is not None


def test_temporary_rate_limit_parses_retry_info_and_recovers(tmp_path: Path):
    db = Database(tmp_path / "rl.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "rl.db"),
        llm_provider="gemini",
        gemini_api_key="test-key",
        gemini_model="gemini-3.8-flash",
        ollama_fallback_enabled=False,
        embedding_backend="hash",
    )

    state = {"count": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        state["count"] += 1
        if state["count"] == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "message": "Rate limit exceeded per minute",
                        "status": "RESOURCE_EXHAUSTED",
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel"}],
                            },
                            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "45.5s"},
                        ],
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "about": "Test",
                                            "content_type": "note",
                                            "summary": "Recovered after rate limit",
                                            "tags": ["test"],
                                            "claims": [],
                                            "why_saved": "ref",
                                            "suggested_collection": None,
                                            "confidence": 0.9,
                                            "signals_mismatch": False,
                                            "signals_mismatch_reason": None,
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {"totalTokenCount": 50},
            },
        )

    gemini = GeminiProvider(api_key="test-key", client=httpx.Client(transport=httpx.MockTransport(handler)))
    router = ProviderRouter(settings=settings, db=db, gemini=gemini)

    p, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/RL1/", caption="Hello"))
    jid = db.enqueue_job(p["id"])

    assert process_one_job(db, settings, router) is True
    job = db.get_post_jobs(p["id"])[0]
    assert job["last_error_category"] == "rate_limit"
    # Verify RetryInfo 45.5s was parsed and persisted into suspension
    susp = db.get_blocking_suspension("gemini", model=settings.gemini_model)
    assert susp is not None
    assert susp["error_category"] == "rate_limit"
    assert abs(float(susp["retry_after_seconds"]) - 45.5) < 0.01

    # Simulate expiry of temporary suspension + due time -> job recovers
    future = (datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat()
    assert db.get_blocking_suspension("gemini", now_iso=future) is None
    with db.connect() as conn:
        conn.execute("UPDATE analysis_jobs SET next_run_at = ? WHERE id = ?", ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(), jid))
    assert process_one_job(db, settings, router) is True
    assert db.get_post(p["id"])["status"] == "analyzed"


@pytest.mark.parametrize(
    ("status_code", "body", "expected_cat"),
    [
        (
            400,
            {"error": {"code": 400, "message": "API key not valid", "status": "INVALID_ARGUMENT", "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}]}},
            "auth_error",
        ),
        (
            403,
            {"error": {"code": 403, "message": "Permission denied", "status": "PERMISSION_DENIED"}},
            "billing_or_permission",
        ),
        (
            404,
            {"error": {"code": 404, "message": "Model not found", "status": "NOT_FOUND"}},
            "model_invalid",
        ),
    ],
)
def test_auth_billing_and_model_errors_suspend_for_manual_action(tmp_path: Path, status_code: int, body: dict, expected_cat: str):
    db = Database(tmp_path / f"err_{status_code}.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / f"err_{status_code}.db"),
        llm_provider="gemini",
        gemini_api_key="invalid-secret-key",
        gemini_model="bad-model",
        ollama_fallback_enabled=False,
        embedding_backend="hash",
    )
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, json=body)

    gemini = GeminiProvider(api_key=settings.gemini_api_key, model=settings.gemini_model, client=httpx.Client(transport=httpx.MockTransport(handler)))
    router = ProviderRouter(settings=settings, db=db, gemini=gemini)

    p1, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/A1/", caption="A1"))
    p2, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/A2/", caption="A2"))
    db.enqueue_job(p1["id"])
    db.enqueue_job(p2["id"])

    assert process_one_job(db, settings, router) is True
    assert process_one_job(db, settings, router) is False
    assert calls == 1

    proc = get_effective_processing_state(db, settings)
    assert proc["state"] == "provider_suspended"
    assert proc["error_category"] == expected_cat
    assert proc["requires_manual_action"] is True
    assert proc["suspended_until"] is None
    # Job 1 never burned retries and p2 stays queued
    j1 = db.get_post_jobs(p1["id"])[0]
    assert j1["attempts"] == 0
    assert j1["deferrals_count"] == 1


def test_leases_stale_job_recovery_and_duplicate_job_prevention(tmp_path: Path):
    db = Database(tmp_path / "lease.db")
    db.init_schema()
    now_dt = datetime.now(timezone.utc)

    p_live, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/LIVE/", caption="live"))
    p_stale, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/STALE/", caption="stale"))
    p_legacy, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/LEG/", caption="legacy"))

    # Duplicate active job prevention across full_analysis & reanalyze
    jid1 = db.enqueue_job(p_live["id"], job_type="full_analysis")
    jid2 = db.enqueue_job(p_live["id"], job_type="full_analysis")
    jid3 = db.enqueue_job(p_live["id"], job_type="reanalyze")
    assert jid1 == jid2 == jid3
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                """
                INSERT INTO analysis_jobs (post_id, job_type, status, attempts, max_attempts, next_run_at, created_at, updated_at)
                VALUES (?, 'full_analysis', 'queued', 0, 5, ?, ?, ?)
                """,
                (p_live["id"], now_dt.isoformat(), now_dt.isoformat(), now_dt.isoformat()),
            )

    # Claim p_live via fetch_due_job -> sets worker_id, heartbeat_at, lease_expires_at
    claimed = db.fetch_due_job(worker_id="live-worker-1", lease_seconds=180)
    assert claimed is not None
    assert claimed["worker_id"] == "live-worker-1"
    assert claimed["lease_expires_at"] is not None
    assert db.renew_job_lease(claimed["id"], "live-worker-1", lease_seconds=240, claim_token=claimed["claim_token"]) is True
    assert db.renew_job_lease(claimed["id"], "wrong-worker", lease_seconds=240, claim_token=claimed["claim_token"]) is False

    # Seed expired lease on p_stale and stranded legacy NULL-lease on p_legacy
    j_stale = db.enqueue_job(p_stale["id"])
    j_legacy = db.enqueue_job(p_legacy["id"])
    past_iso = (now_dt - timedelta(seconds=600)).isoformat()
    with db.connect() as conn:
        conn.execute(
            "UPDATE analysis_jobs SET status='running', attempts=1, worker_id='dead-w', lease_expires_at=? WHERE id=?",
            (past_iso, j_stale),
        )
        conn.execute(
            "UPDATE analysis_jobs SET status='running', attempts=1, worker_id=NULL, lease_expires_at=NULL, updated_at=? WHERE id=?",
            (past_iso, j_legacy),
        )
        conn.execute("UPDATE posts SET status='analyzing' WHERE id IN (?, ?, ?)", (p_live["id"], p_stale["id"], p_legacy["id"]))

    # Dry run must inspect without mutating
    dry = db.recover_stale_running_jobs(dry_run=True, legacy_grace_seconds=300)
    assert dry["dry_run"] is True
    assert dry["stale_running_count"] == 2
    assert {j["id"] for j in dry["jobs"]} == {j_stale, j_legacy}
    assert db.get_post_jobs(p_stale["id"])[0]["status"] == "running"

    # Execute recovery -> resets ONLY stale & legacy, leaving live-worker-1 untouched!
    applied = db.recover_stale_running_jobs(dry_run=False, legacy_grace_seconds=300)
    assert applied["recovered_count"] == 2
    assert set(applied["recovered_job_ids"]) == {j_stale, j_legacy}
    assert db.get_post_jobs(p_live["id"])[0]["status"] == "running"
    assert db.get_post_jobs(p_stale["id"])[0]["status"] == "retry_wait"
    assert db.get_post_jobs(p_legacy["id"])[0]["status"] == "retry_wait"
    assert db.get_post(p_live["id"])["status"] == "analyzing"
    assert db.get_post(p_stale["id"])["status"] == "pending_analysis"
    assert db.get_post(p_legacy["id"])["status"] == "pending_analysis"


def test_partial_stage_recovery_and_incremental_reanalysis(tmp_path: Path):
    db = Database(tmp_path / "ckpt.db")
    db.init_schema()
    fixtures_dir = tmp_path / "fixtures"
    fixtures_dir.mkdir(parents=True)
    vid_path = _make_sample_video(fixtures_dir / "reel.mp4", with_audio=True, frame_count=40, fps=2)

    settings = Settings(
        db_path=str(tmp_path / "ckpt.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        trusted_local_media_roots=[str(fixtures_dir)],
        frame_sample_min=2,
        frame_sample_max=2,
    )
    post, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/reel/CKPT1/",
            media_type="reel",
            media_urls=[{"url": str(vid_path), "kind": "video", "index": 0}],
            caption="Initial recipe video",
        )
    )

    counts = {"ocr": 0, "transcribe": 0, "reconcile_calls": 0}

    def counting_ocr(_path: Path) -> str:
        counts["ocr"] += 1
        return "250g flour"

    def counting_transcribe(_path: Path) -> str:
        counts["transcribe"] += 1
        return "Mix gently for five minutes"

    class _FlakyRouter(ProviderRouter):
        def generate(self, prompt: str, **kwargs):
            if kwargs.get("expect_json"):
                counts["reconcile_calls"] += 1
                if counts["reconcile_calls"] == 1:
                    raise RateLimitError("Transient reconcile 429", retry_after=10.0, error_category="daily_quota_exhausted")
            return super().generate(prompt, **kwargs)

    router = _FlakyRouter(settings=settings, db=db)

    # 1. Partial failure during reconcile persists upstream checkpoints
    with pytest.raises(RateLimitError):
        run_post_analysis(db, settings, router, post["id"], ocr_fn=counting_ocr, transcribe_fn=counting_transcribe)

    cps_after_fail = db.get_stage_checkpoints(post["id"])
    assert {"media_retrieval", "video_frames", "audio_extraction", "ocr", "audio_analysis", "vision"}.issubset(cps_after_fail.keys())
    assert "reconcile" not in cps_after_fail
    ocr_runs_before = counts["ocr"]
    assert ocr_runs_before >= 1

    # 2. Recovery run reuses upstream stages (0 OCR calls! 0 Whisper calls!)
    counts["reconcile_calls"] = 1
    out1 = run_post_analysis(db, settings, router, post["id"], ocr_fn=counting_ocr, transcribe_fn=counting_transcribe)
    assert out1["status"] == "analyzed"
    assert counts["ocr"] == ocr_runs_before  # Reused!
    assert counts["transcribe"] == 0  # Mock video audio may be silent or reused

    ae_updated_at_1 = db.get_stage_checkpoints(post["id"])["audio_extraction"]["updated_at"]
    vf_updated_at_1 = db.get_stage_checkpoints(post["id"])["video_frames"]["updated_at"]

    # 3. Changing frame_sample_max invalidates video_frames + ocr + vision, NOT audio_extraction/audio_analysis
    settings_more_frames = settings.model_copy(update={"frame_sample_min": 4, "frame_sample_max": 5})
    out2 = run_post_analysis(db, settings_more_frames, router, post["id"], ocr_fn=counting_ocr, transcribe_fn=counting_transcribe)
    assert out2["status"] == "analyzed"
    assert counts["ocr"] > ocr_runs_before
    cps2 = db.get_stage_checkpoints(post["id"])
    assert cps2["video_frames"]["updated_at"] != vf_updated_at_1
    assert cps2["audio_extraction"]["updated_at"] == ae_updated_at_1

    # 4. Changing caption invalidates reconcile ONLY, keeping media/frames/audio/ocr/vision reused
    ocr_before_caption = counts["ocr"]
    vf_updated_at_2 = cps2["video_frames"]["updated_at"]
    db.update_post_fields(post["id"], {"caption": "Updated sourdough baking caption"}, increment_edit_revision=True)
    reconcile_before = counts["reconcile_calls"]
    run_post_analysis(db, settings_more_frames, router, post["id"], ocr_fn=counting_ocr, transcribe_fn=counting_transcribe)
    assert counts["ocr"] == ocr_before_caption
    assert db.get_stage_checkpoints(post["id"])["video_frames"]["updated_at"] == vf_updated_at_2
    assert counts["reconcile_calls"] > reconcile_before


def test_preserves_previous_analysis_concurrent_edits_and_richer_captures(tmp_path: Path):
    db = Database(tmp_path / "preserve.db")
    db.init_schema()
    settings = Settings(db_path=str(tmp_path / "preserve.db"), llm_provider="mock", embedding_backend="hash")
    router = ProviderRouter(settings=settings, db=db)

    # Rich initial capture (detail capture)
    rich_caption = "Complete 10-step croissant lamination technique with butter temperatures and folding intervals."
    post, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/RICH1/",
            shortcode="RICH1",
            caption=rich_caption,
            source="detail",
            media_type="carousel",
            media_urls=[
                {"url": "https://scontent.cdninstagram.com/slide1.jpg", "kind": "image", "index": 0},
                {"url": "https://scontent.cdninstagram.com/slide2.jpg", "kind": "image", "index": 1},
            ],
            top_comments=["Great hydration tip!"],
        )
    )
    # Weaker later capture from grid card must NOT overwrite richer caption/carousel/comments
    merged, is_new = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/RICH1?igsh=abc123",
            shortcode="RICH1",
            caption="Complete 10-step...",
            source="saved_tab",
            media_type="image",
            media_urls=[{"url": "https://scontent.cdninstagram.com/thumb.jpg", "kind": "image", "index": 0}],
            top_comments=[],
        )
    )
    assert is_new is False
    assert merged["id"] == post["id"]
    assert merged["caption"] == rich_caption
    assert merged["media_type"] == "carousel"
    assert len(merged["media_urls"]) == 2
    assert len(merged["top_comments"]) == 1

    # Initial analysis succeeds
    first = run_post_analysis(db, settings, router, post["id"])
    orig_summary = first["ai_summary"]
    assert first["status"] == "analyzed"

    # Reanalysis snapshot preserves previous analysis if reanalysis fails
    db.begin_reanalysis_snapshot(post["id"])
    assert db.get_post(post["id"])["reanalysis_in_progress"] is True
    assert db.get_post(post["id"])["previous_analysis"]["ai_summary"] == orig_summary

    class _ExplodingRouter(ProviderRouter):
        def generate(self, prompt: str, **kwargs):
            raise ProviderError("Temporary failure")

    with pytest.raises(ProviderError):
        run_post_analysis(db, settings, _ExplodingRouter(settings=settings, db=db), post["id"], force_full_reanalysis=True)

    after_fail = db.get_post(post["id"])
    assert after_fail["status"] == "analyzed"
    assert after_fail["ai_summary"] == orig_summary
    assert after_fail["reanalysis_last_error"] is not None

    # Concurrent user edit mid-reanalysis is preserved during atomic publication
    rev_before = after_fail["edit_revision"]
    db.update_post_fields(post["id"], {"user_note": "Concurrent note added mid-run", "final_collection": "Pastry"}, increment_edit_revision=True)
    published, concurrent = db.publish_analysis_atomically(
        post["id"],
        {"ai_summary": "Freshly updated summary", "status": "analyzed"},
        expected_edit_revision=rev_before,
    )
    assert concurrent is True
    assert published["ai_summary"] == "Freshly updated summary"
    assert published["user_note"] == "Concurrent note added mid-run"
    assert published["final_collection"] == "Pastry"
    assert published["reanalysis_in_progress"] is False


def test_media_assets_hash_distinguishes_query_params(tmp_path: Path):
    db = Database(tmp_path / "assets.db")
    db.init_schema()
    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/QPARAM/", caption="img"))
    cache_root = tmp_path / "media"

    img_a = _make_sample_image(tmp_path / "a.jpg", color=(10, 20, 30))
    img_b = _make_sample_image(tmp_path / "b.jpg", color=(200, 10, 10))
    bytes_a = img_a.read_bytes()
    bytes_b = img_b.read_bytes()

    def client_handler(req: httpx.Request) -> httpx.Response:
        if "v=2" in str(req.url):
            return httpx.Response(200, content=bytes_b, headers={"content-type": "image/jpeg"})
        return httpx.Response(200, content=bytes_a, headers={"content-type": "image/jpeg"})

    mock_http = httpx.Client(transport=httpx.MockTransport(client_handler))
    res1 = cache_media_items(
        post["id"],
        [{"url": "https://scontent.cdninstagram.com/pic.jpg?v=1", "kind": "image"}],
        cache_root,
        http_client=mock_http,
        asset_db=db,
        resolve_dns=lambda _h, _p: ["93.184.216.34"],
    )
    res2 = cache_media_items(
        post["id"],
        [{"url": "https://scontent.cdninstagram.com/pic.jpg?v=2", "kind": "image"}],
        cache_root,
        http_client=mock_http,
        asset_db=db,
        resolve_dns=lambda _h, _p: ["93.184.216.34"],
    )
    assert res1[0][0].read_bytes() == bytes_a
    assert res2[0][0].read_bytes() == bytes_b
    assert res1[0][0] != res2[0][0]


def test_migration_idempotency_conflict_safety_and_recovery_dry_run_api(tmp_path: Path):
    # Create pre-Phase-2B.1 schema with existing posts, jobs, corrections, usage
    db_file = tmp_path / "legacy_2a.db"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE posts (
            id TEXT PRIMARY KEY,
            url TEXT UNIQUE NOT NULL,
            platform TEXT NOT NULL DEFAULT 'instagram',
            shortcode TEXT,
            author TEXT,
            caption TEXT,
            hashtags_json TEXT NOT NULL DEFAULT '[]',
            posted_at TEXT,
            top_comments_json TEXT NOT NULL DEFAULT '[]',
            media_urls_json TEXT NOT NULL DEFAULT '[]',
            media_type TEXT NOT NULL DEFAULT 'unknown',
            raw_captured_json TEXT NOT NULL DEFAULT '{}',
            media_paths_json TEXT NOT NULL DEFAULT '[]',
            extracted_text TEXT,
            ocr_text TEXT,
            transcript TEXT,
            audio_classification TEXT,
            visual_descriptions_json TEXT NOT NULL DEFAULT '[]',
            ai_summary TEXT,
            about TEXT,
            tags_json TEXT NOT NULL DEFAULT '[]',
            content_type TEXT,
            why_saved TEXT,
            claims_json TEXT NOT NULL DEFAULT '[]',
            fact_check_json TEXT NOT NULL DEFAULT '[]',
            fact_check_status TEXT NOT NULL DEFAULT 'not_applicable',
            signals_mismatch INTEGER NOT NULL DEFAULT 0,
            signals_mismatch_reason TEXT,
            confidence REAL,
            suggested_collection TEXT,
            user_note TEXT,
            user_reason TEXT,
            user_tags_json TEXT NOT NULL DEFAULT '[]',
            final_collection TEXT,
            move_confirmed INTEGER NOT NULL DEFAULT 0,
            moved_at TEXT,
            status TEXT NOT NULL DEFAULT 'pending_analysis',
            last_error TEXT,
            embedding_json TEXT,
            unavailable_layers_json TEXT NOT NULL DEFAULT '[]',
            analysis_progress_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            analyzed_at TEXT
        );
        CREATE TABLE correction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            previous_json TEXT NOT NULL,
            updated_json TEXT NOT NULL,
            user_note TEXT,
            user_reason TEXT,
            user_tags_json TEXT NOT NULL DEFAULT '[]',
            final_collection TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE collections (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, description TEXT, is_existing_instagram INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);
        CREATE TABLE analysis_jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, post_id TEXT NOT NULL, job_type TEXT NOT NULL DEFAULT 'full_analysis', status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL DEFAULT 5, next_run_at TEXT NOT NULL, last_error TEXT, payload_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE usage_ledger (id INTEGER PRIMARY KEY AUTOINCREMENT, month_key TEXT NOT NULL, day_key TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, requests_count INTEGER NOT NULL DEFAULT 1, tokens_used INTEGER NOT NULL DEFAULT 0, action_type TEXT NOT NULL DEFAULT 'llm_call', post_id TEXT, created_at TEXT NOT NULL);
        """
    )
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    conn.execute(
        "INSERT INTO posts (id, url, shortcode, author, user_note, status, created_at, updated_at) VALUES ('p1', 'https://instagram.com/p/OLD1', 'OLD1', 'u', 'keep note', 'analyzing', ?, ?)",
        (old_ts, old_ts),
    )
    conn.execute(
        "INSERT INTO analysis_jobs (post_id, status, attempts, next_run_at, updated_at, created_at) VALUES ('p1', 'running', 1, ?, ?, ?)",
        (old_ts, old_ts, old_ts),
    )
    conn.commit()
    conn.close()

    # Run migration twice (idempotent) + check integrity + inspect dry-run endpoint
    db = Database(db_file)
    db.init_schema()
    db.init_schema()

    with db.connect() as c:
        assert c.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert c.execute("PRAGMA foreign_key_check").fetchall() == []
        migs = [r[0] for r in c.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
        assert migs == [1, 2, 3, 4, 5, 6, 7, 8, 9]
        assert db.get_post("p1")["user_note"] == "keep note"
        assert db.get_post("p1")["platform_post_id"] == "OLD1"

    settings = Settings(db_path=str(db_file), llm_provider="mock", enable_background_worker=False, api_token="p2b1-token")
    from app.main import create_app

    app = create_app(settings)
    with _auth_client(app) as client:
        dry = client.get("/dashboard/api/recovery/dry-run")
        assert dry.status_code == 200
        body = dry.json()
        assert body["dry_run"] is True
        assert body["stale_running_count"] == 1
        assert body["stale_running_jobs"][0]["post_id"] == "p1"

        # Verify conflict-safe migration handles legacy duplicate platform_post_id gracefully without data loss
        conflict_db_file = tmp_path / "conflict.db"
        conn2 = sqlite3.connect(conflict_db_file)
        conn2.executescript(
            """
            CREATE TABLE posts (
                id TEXT PRIMARY KEY,
                url TEXT UNIQUE NOT NULL,
                platform TEXT NOT NULL DEFAULT 'instagram',
                shortcode TEXT,
                author TEXT, caption TEXT,
                hashtags_json TEXT NOT NULL DEFAULT '[]',
                posted_at TEXT,
                top_comments_json TEXT NOT NULL DEFAULT '[]',
                media_urls_json TEXT NOT NULL DEFAULT '[]',
                media_type TEXT NOT NULL DEFAULT 'unknown',
                raw_captured_json TEXT NOT NULL DEFAULT '{}',
                media_paths_json TEXT NOT NULL DEFAULT '[]',
                extracted_text TEXT, ocr_text TEXT, transcript TEXT, audio_classification TEXT,
                visual_descriptions_json TEXT NOT NULL DEFAULT '[]',
                ai_summary TEXT, about TEXT, tags_json TEXT NOT NULL DEFAULT '[]',
                content_type TEXT, why_saved TEXT, claims_json TEXT NOT NULL DEFAULT '[]',
                fact_check_json TEXT NOT NULL DEFAULT '[]',
                fact_check_status TEXT NOT NULL DEFAULT 'not_applicable',
                signals_mismatch INTEGER NOT NULL DEFAULT 0, signals_mismatch_reason TEXT,
                confidence REAL, suggested_collection TEXT, user_note TEXT, user_reason TEXT,
                user_tags_json TEXT NOT NULL DEFAULT '[]', final_collection TEXT,
                move_confirmed INTEGER NOT NULL DEFAULT 0, moved_at TEXT,
                status TEXT NOT NULL DEFAULT 'pending_analysis', last_error TEXT, embedding_json TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL, analyzed_at TEXT
            );
            CREATE TABLE correction_history (id INTEGER PRIMARY KEY AUTOINCREMENT, post_id TEXT NOT NULL, version INTEGER NOT NULL, previous_json TEXT NOT NULL, updated_json TEXT NOT NULL, user_note TEXT, user_reason TEXT, user_tags_json TEXT NOT NULL DEFAULT '[]', final_collection TEXT, created_at TEXT NOT NULL);
            CREATE TABLE collections (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, description TEXT, is_existing_instagram INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL);
            CREATE TABLE analysis_jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, post_id TEXT NOT NULL, job_type TEXT NOT NULL DEFAULT 'full_analysis', status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL DEFAULT 5, next_run_at TEXT NOT NULL, last_error TEXT, payload_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE usage_ledger (id INTEGER PRIMARY KEY AUTOINCREMENT, month_key TEXT NOT NULL, day_key TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, requests_count INTEGER NOT NULL DEFAULT 1, tokens_used INTEGER NOT NULL DEFAULT 0, action_type TEXT NOT NULL DEFAULT 'llm_call', post_id TEXT, created_at TEXT NOT NULL);
            """
        )
        conn2.execute("INSERT INTO posts (id, url, shortcode, created_at, updated_at) VALUES ('c1', 'https://ig.com/p/DUP?a=1', 'DUP', ?, ?)", (old_ts, old_ts))
        conn2.execute("INSERT INTO posts (id, url, shortcode, created_at, updated_at) VALUES ('c2', 'https://ig.com/p/DUP?a=2', 'DUP', ?, ?)", (old_ts, old_ts))
        conn2.commit()
        conn2.close()

        conflict_db = Database(conflict_db_file)
        conflict_db.init_schema()
        assert conflict_db.get_post("c1") is not None
        assert conflict_db.get_post("c2") is not None
