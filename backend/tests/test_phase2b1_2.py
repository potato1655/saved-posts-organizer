"""Phase 2B.1.2 corrective regression tests: universal per-post ownership fencing and overlapping partial capture preservation."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as wait_futures
import json
from pathlib import Path
import threading
from fastapi.testclient import TestClient
import pytest

from app.config import Settings
from app.db import AnalysisOwnershipConflictError, Database
from app.models import PostCaptureRequest
from app.pipeline.runner import run_post_analysis
from app.providers.base import ProviderError
from app.providers.mock import MockProvider
from app.providers.router import ProviderRouter
from app.queue import QueueWorker, process_one_job


def _auth_client(app, token: str = "tok-2b12") -> TestClient:
    return TestClient(app, headers={"Authorization": f"Bearer {token}", "Host": "127.0.0.1:8765"})


def _img(url: str, *, kind: str = "image", index: int | None = 0) -> dict:
    item = {"url": url, "kind": kind}
    if index is not None:
        item["index"] = index
    return item


def _media_paths_only(post: dict) -> list[str]:
    from app.db import normalize_media_identity_url

    return [normalize_media_identity_url(m["url"] if isinstance(m, dict) else str(m)) for m in post.get("media_urls", [])]


def test_single_ownership_blocks_debug_replay_and_manual_reanalyze_during_active_job(tmp_path: Path, monkeypatch):
    from app.main import create_app

    # Suppress only the uncontrolled lifespan worker so Worker B deterministically owns the claim
    monkeypatch.setattr(QueueWorker, "start", lambda self: None)

    provider_calls = 0

    class CountingMock(MockProvider):
        def generate(self, prompt: str, **kwargs):
            nonlocal provider_calls
            provider_calls += 1
            return super().generate(prompt, **kwargs)

    settings = Settings(
        db_path=str(tmp_path / "own_active.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=True,
        queue_poll_interval_seconds=60.0,
        api_token="tok-2b12",
    )
    app = create_app(settings)
    app.state.provider_router = ProviderRouter(settings=settings, db=app.state.db, mock=CountingMock())
    db: Database = app.state.db

    with _auth_client(app) as client:
        cap = client.post(
            "/posts/capture",
            json={"url": "https://www.instagram.com/p/ACTIVEOWN1/", "caption": "Post currently owned by worker B"},
        )
        assert cap.status_code == 201
        post_id = cap.json()["id"]

        # Worker B claims the job atomically
        claim_b = db.fetch_due_job(worker_id="worker-B", lease_seconds=300)
        assert claim_b is not None
        assert claim_b["status"] == "running"

        # Inject CountingMock through app factory by verifying zero DB writes / 409
        r_replay = client.post(f"/debug/replay/{post_id}")
        assert r_replay.status_code == 409
        assert r_replay.json()["code"] == "analysis_in_progress"
        assert r_replay.json()["conflicting_job_id"] == claim_b["id"]

        # Direct run_post_analysis also rejects atomically with 0 provider calls
        counting_router = ProviderRouter(settings=settings, db=db, mock=CountingMock())
        with pytest.raises(AnalysisOwnershipConflictError):
            run_post_analysis(db, settings, counting_router, post_id)

        # Manual reanalyze endpoints cannot clobber Worker B either
        r_post_re = client.post(f"/posts/{post_id}/reanalyze")
        assert r_post_re.status_code == 409
        assert r_post_re.json()["code"] == "analysis_in_progress"

        r_dash_re = client.post(f"/dashboard/api/posts/{post_id}/reanalyze")
        assert r_dash_re.status_code == 409
        assert r_dash_re.json()["code"] == "analysis_in_progress"

        assert provider_calls == 0
        post_after = db.get_post(post_id)
        assert post_after is not None
        assert post_after["status"] == "pending_analysis"
        assert post_after["ai_summary"] is None
        job_after = db.get_post_jobs(post_id)[0]
        assert job_after["status"] == "running"
        assert job_after["claim_token"] == claim_b["claim_token"]


def test_simultaneous_debug_replay_requests_allow_only_one_execution(tmp_path: Path, monkeypatch):
    from app.main import create_app

    monkeypatch.setattr(QueueWorker, "start", lambda self: None)

    settings = Settings(
        db_path=str(tmp_path / "sim_replay.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=True,
        queue_poll_interval_seconds=60.0,
        api_token="tok-2b12",
    )
    app = create_app(settings)
    db: Database = app.state.db
    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/SIMUL1/", caption="Simultaneous replay test"))

    entered = threading.Event()
    release = threading.Event()
    calls_lock = threading.Lock()
    reconcile_calls = 0

    orig_attr = MockProvider.generate

    def slow_generate(self, prompt: str, **kwargs):
        nonlocal reconcile_calls
        with calls_lock:
            reconcile_calls += 1
        entered.set()
        assert release.wait(timeout=5.0)
        return orig_attr(self, prompt, **kwargs)

    monkeypatch.setattr(MockProvider, "generate", slow_generate)
    try:
        barrier = threading.Barrier(2)

        def _call_replay():
            c = _auth_client(app)
            barrier.wait(timeout=5.0)
            return c.post(f"/debug/replay/{post['id']}")

        with _auth_client(app):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_call_replay)
                f2 = pool.submit(_call_replay)
                assert entered.wait(timeout=5.0)
                # Loser cannot enter provider and finishes deterministically while winner waits on `release`
                done, pending = wait_futures([f1, f2], timeout=5.0, return_when=FIRST_COMPLETED)
                assert len(done) == 1 and len(pending) == 1
                release.set()
                r1 = f1.result(timeout=5.0)
                r2 = f2.result(timeout=5.0)

        statuses = sorted([r1.status_code, r2.status_code])
        assert statuses == [200, 409]
        conflict_resp = r2 if r2.status_code == 409 else r1
        assert conflict_resp.json()["code"] == "analysis_in_progress"
        assert reconcile_calls == 1
        assert db.get_post_jobs(post["id"])[0]["status"] == "completed"
    finally:
        release.set()


def test_debug_replay_racing_queue_claim_runs_exactly_once(tmp_path: Path, monkeypatch):
    from app.main import create_app

    monkeypatch.setattr(QueueWorker, "start", lambda self: None)

    settings = Settings(
        db_path=str(tmp_path / "race_q.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=True,
        queue_poll_interval_seconds=60.0,
        api_token="tok-2b12",
    )
    app = create_app(settings)
    db: Database = app.state.db
    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/RACEQ1/", caption="Queue vs replay race"))
    db.enqueue_job(post["id"], job_type="full_analysis")

    barrier = threading.Barrier(2)
    entered = threading.Event()
    release = threading.Event()
    calls_lock = threading.Lock()
    gen_calls = 0
    orig_attr = MockProvider.generate

    def gated_generate(self, prompt: str, **kwargs):
        nonlocal gen_calls
        with calls_lock:
            gen_calls += 1
        entered.set()
        assert release.wait(timeout=5.0)
        return orig_attr(self, prompt, **kwargs)

    monkeypatch.setattr(MockProvider, "generate", gated_generate)
    try:
        router = ProviderRouter(settings=settings, db=db)

        def _worker():
            barrier.wait(timeout=5.0)
            return process_one_job(db, settings, router, worker_id="race-worker")

        def _replay():
            c = _auth_client(app)
            barrier.wait(timeout=5.0)
            return c.post(f"/debug/replay/{post['id']}")

        with _auth_client(app):
            with ThreadPoolExecutor(max_workers=2) as pool:
                fw = pool.submit(_worker)
                fr = pool.submit(_replay)
                # Winner enters provider generation; loser immediately rejects without touching provider
                assert entered.wait(timeout=5.0)
                done, pending = wait_futures([fw, fr], timeout=5.0, return_when=FIRST_COMPLETED)
                assert len(done) == 1 and len(pending) == 1
                release.set()
                w_res = fw.result(timeout=5.0)
                r_res = fr.result(timeout=5.0)

        assert gen_calls == 1
        assert (w_res is True and r_res.status_code == 409) or (w_res is False and r_res.status_code == 200)
        assert len(db.get_post_jobs(post["id"])) == 1
        assert db.get_post_jobs(post["id"])[0]["status"] == "completed"
    finally:
        release.set()


def test_fixture_analysis_and_cli_reject_when_target_post_is_active(tmp_path: Path, monkeypatch):
    from app.main import create_app
    from scripts import replay_post as replay_cli

    monkeypatch.setattr(QueueWorker, "start", lambda self: None)

    fixture_file = Path(__file__).resolve().parent.parent / "fixtures" / "sample_posts.json"
    fixtures = json.loads(fixture_file.read_text(encoding="utf-8"))
    target_fixture = fixtures[1]  # second fixture post

    calls = 0
    orig_attr = MockProvider.generate

    def counting_gen(self, prompt: str, **kwargs):
        nonlocal calls
        calls += 1
        return orig_attr(self, prompt, **kwargs)

    monkeypatch.setattr(MockProvider, "generate", counting_gen)
    settings = Settings(
        db_path=str(tmp_path / "fix_active.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=True,
        queue_poll_interval_seconds=60.0,
        api_token="tok-2b12",
    )
    app = create_app(settings)
    db: Database = app.state.db
    existing_fix, _ = db.upsert_captured_post(PostCaptureRequest(**target_fixture))
    db.enqueue_job(existing_fix["id"], job_type="full_analysis")
    active_claim = db.fetch_due_job(worker_id="worker-fixture", lease_seconds=300)
    assert active_claim is not None

    with _auth_client(app) as client:
        resp = client.post("/debug/fixtures/load", params={"analyze": True})
        assert resp.status_code == 409
        assert resp.json()["code"] == "analysis_in_progress"
        assert resp.json()["post_id"] == existing_fix["id"]
        assert calls == 0

    # CLI replay_post.py --post-id and --load-fixtures --analyze-all both respect ownership lock
    monkeypatch.setattr(replay_cli, "get_settings", lambda: settings)
    monkeypatch.setattr("sys.argv", ["replay_post.py", "--post-id", existing_fix["id"]])
    assert replay_cli.main() == 3
    monkeypatch.setattr("sys.argv", ["replay_post.py", "--load-fixtures", "--analyze-all"])
    assert replay_cli.main() == 3
    assert calls == 0


def test_direct_ownership_released_after_failure_allows_retry(tmp_path: Path, monkeypatch):
    from app.main import create_app

    monkeypatch.setattr(QueueWorker, "start", lambda self: None)

    settings = Settings(
        db_path=str(tmp_path / "fail_release.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=True,
        queue_poll_interval_seconds=60.0,
        api_token="tok-2b12",
    )
    app = create_app(settings)
    db: Database = app.state.db
    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/FAILREL1/", caption="Failure releases ownership"))

    class BoomRouter(ProviderRouter):
        def generate(self, prompt: str, **kwargs):
            raise ProviderError("Simulated provider boom")

    with pytest.raises(ProviderError):
        run_post_analysis(db, settings, BoomRouter(settings=settings, db=db), post["id"])

    jobs_after_fail = db.get_post_jobs(post["id"])
    assert len(jobs_after_fail) == 1
    assert jobs_after_fail[0]["status"] == "failed"
    assert jobs_after_fail[0]["claim_token"] is None
    assert jobs_after_fail[0]["worker_id"] is None

    # Subsequent debug replay immediately acquires clean ownership and completes 200
    with _auth_client(app) as client:
        ok = client.post(f"/debug/replay/{post['id']}")
        assert ok.status_code == 200
        assert ok.json()["post"]["status"] == "analyzed"
        assert db.get_post_jobs(post["id"])[0]["status"] == "completed"


def test_overlapping_and_disjoint_partial_captures_preserve_evidence(tmp_path: Path):
    db = Database(tmp_path / "overlap_merge.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "overlap_merge.db"),
        media_cache_dir=str(tmp_path / "media"),
        llm_provider="mock",
        embedding_backend="hash",
    )

    def _u(name: str, sig: str = "1") -> str:
        return f"https://scontent.cdninstagram.com/v/{name}.jpg?oe={sig}&oh=h{sig}"

    # 1. [A, B] -> [B, C, D]: MUST preserve A and merge B, C, D cleanly without duplicates
    db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/OVLP1/",
            media_type="carousel",
            media_urls=[_img(_u("A"), index=0), _img(_u("B", "1"), index=1)],
            source="detail",
        )
    )
    m1, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/OVLP1/",
            media_type="carousel",
            media_urls=[_img(_u("B", "2"), index=0), _img(_u("C"), index=1), _img(_u("D"), index=2)],
            source="detail",
        )
    )
    assert _media_paths_only(m1) == [
        "https://scontent.cdninstagram.com/v/A.jpg",
        "https://scontent.cdninstagram.com/v/B.jpg",
        "https://scontent.cdninstagram.com/v/C.jpg",
        "https://scontent.cdninstagram.com/v/D.jpg",
    ]
    assert "oe=2" in m1["media_urls"][1]["url"]  # Signed URL refreshed on B
    assert m1["raw_captured"]["media_merge"]["order_ambiguous"] is True
    assert all(m.get("order_confirmed") is False for m in m1["media_urls"])

    # 2. [B, C, D] -> [A, B]: anchors A before B and retains C, D
    db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/OVLP2/",
            media_type="carousel",
            media_urls=[_img(_u("B"), index=0), _img(_u("C"), index=1), _img(_u("D"), index=2)],
            source="detail",
        )
    )
    m2, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/OVLP2/",
            media_type="carousel",
            media_urls=[_img(_u("A"), index=0), _img(_u("B", "9"), index=1)],
            source="detail",
        )
    )
    assert _media_paths_only(m2) == [
        "https://scontent.cdninstagram.com/v/A.jpg",
        "https://scontent.cdninstagram.com/v/B.jpg",
        "https://scontent.cdninstagram.com/v/C.jpg",
        "https://scontent.cdninstagram.com/v/D.jpg",
    ]
    assert m2["raw_captured"]["media_merge"]["order_ambiguous"] is True

    # 3. [A, B, C] -> [C, D, E, F]: keeps all 6 items without losing A, B
    db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/OVLP3/",
            media_type="carousel",
            media_urls=[_img(_u("A"), index=0), _img(_u("B"), index=1), _img(_u("C"), index=2)],
            source="detail",
        )
    )
    m3, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/OVLP3/",
            media_type="carousel",
            media_urls=[_img(_u("C"), index=0), _img(_u("D"), index=1), _img(_u("E"), index=2), _img(_u("F"), index=3)],
            source="detail",
        )
    )
    assert len(m3["media_urls"]) == 6
    assert _media_paths_only(m3) == [f"https://scontent.cdninstagram.com/v/{x}.jpg" for x in ("A", "B", "C", "D", "E", "F")]

    # 4. Disjoint partial captures: [A, B] -> [C, D, E] without completeness flag MUST NOT discard A, B or blindly concatenate
    db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/DISJ1/",
            media_type="carousel",
            media_urls=[_img(_u("A"), index=0), _img(_u("B"), index=1)],
            top_comments=[{"author": "u1", "text": "Comment 1", "likes": 1}, {"author": "u2", "text": "Comment 2", "likes": 2}],
            caption="Full detailed sourdough guide with temperature charts and schedule.",
            source="detail",
        )
    )
    m_disj, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/DISJ1/",
            media_type="carousel",
            media_urls=[_img(_u("C"), index=0), _img(_u("D"), index=1), _img(_u("E"), index=2)],
            top_comments=[{"author": "u9", "text": "Unrelated DOM comment", "likes": 1}],
            caption="Short unrelated snippet",
            source="detail",
        )
    )
    assert _media_paths_only(m_disj) == [
        "https://scontent.cdninstagram.com/v/A.jpg",
        "https://scontent.cdninstagram.com/v/B.jpg",
    ]
    assert m_disj["raw_captured"]["media_merge"]["status"] == "preserved_prior_disjoint_partial"
    assert len(m_disj["top_comments"]) == 2
    assert m_disj["caption"].startswith("Full detailed sourdough guide")

    # 5. Repeated overlapping captures: [A, B] -> [B, C] -> [B_v2, C_v2]
    db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/REP1/",
            media_type="carousel",
            media_urls=[_img(_u("A"), index=0), _img(_u("B", "1"), index=1)],
            source="detail",
        )
    )
    db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/REP1/",
            media_type="carousel",
            media_urls=[_img(_u("B", "2"), index=0), _img(_u("C", "2"), index=1)],
            source="detail",
        )
    )
    m_rep, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/REP1/",
            media_type="carousel",
            media_urls=[_img(_u("B", "3"), index=0), _img(_u("C", "3"), index=1)],
            source="detail",
        )
    )
    assert _media_paths_only(m_rep) == [
        "https://scontent.cdninstagram.com/v/A.jpg",
        "https://scontent.cdninstagram.com/v/B.jpg",
        "https://scontent.cdninstagram.com/v/C.jpg",
    ]
    assert "oe=3" in m_rep["media_urls"][1]["url"]
    assert "oe=3" in m_rep["media_urls"][2]["url"]

    # 6. Confirmed complete replacement replaces with authoritative list and order_ambiguous=False
    m_comp, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/DISJ1/",
            media_type="carousel",
            media_urls=[_img(_u("X"), index=0), _img(_u("Y"), index=1), _img(_u("Z"), index=2)],
            capture_complete=True,
            source="detail",
        )
    )
    assert _media_paths_only(m_comp) == [
        "https://scontent.cdninstagram.com/v/X.jpg",
        "https://scontent.cdninstagram.com/v/Y.jpg",
        "https://scontent.cdninstagram.com/v/Z.jpg",
    ]
    assert m_comp["raw_captured"]["media_merge"]["order_ambiguous"] is False

    # 7. Signed URL refresh & weaker subset recapture preserves analyzed state and reuses checkpoints (0 LLM calls)
    gen_calls = 0

    class CountingRouter(ProviderRouter):
        def generate(self, prompt: str, **kwargs):
            nonlocal gen_calls
            gen_calls += 1
            return super().generate(prompt, **kwargs)

    c_router = CountingRouter(settings=settings, db=db)
    p_ana, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/KEEPANA1/",
            caption="Stable guide with exact steps.",
            media_type="image",
            media_urls=[],
            top_comments=[{"author": "a", "text": "Great tip!", "likes": 1}, {"author": "b", "text": "Saved!", "likes": 2}],
            source="detail",
        )
    )
    first_res = run_post_analysis(db, settings, c_router, p_ana["id"])
    assert first_res["status"] == "analyzed"
    calls_after_first = gen_calls

    # Disjoint weaker recapture leaves material evidence unchanged
    db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/KEEPANA1/",
            caption="Stable",
            media_type="image",
            media_urls=[],
            top_comments=[{"author": "z", "text": "Unrelated comment", "likes": 1}],
            source="saved_tab",
        )
    )
    after_weak = db.get_post(p_ana["id"])
    assert after_weak is not None
    assert after_weak["status"] == "analyzed"
    assert after_weak["ai_summary"] == first_res["ai_summary"]

    run_post_analysis(db, settings, c_router, p_ana["id"])
    assert gen_calls == calls_after_first


def test_background_queue_worker_startup_processes_queued_job(tmp_path: Path, monkeypatch):
    """Integration coverage verifying real FastAPI lifespan QueueWorker startup processes queued jobs."""
    from app.main import create_app

    settings = Settings(
        db_path=str(tmp_path / "bg_worker.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=True,
        queue_poll_interval_seconds=0.05,
        api_token="tok-2b12",
    )
    app = create_app(settings)
    db: Database = app.state.db

    completed_ev = threading.Event()
    orig_complete = db.complete_job

    def _notify_complete(job_id: int, **kwargs):
        res = orig_complete(job_id, **kwargs)
        if res:
            completed_ev.set()
        return res

    monkeypatch.setattr(db, "complete_job", _notify_complete)

    # Seed queued post before lifespan starts background QueueWorker
    post, _ = db.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/BGSTART1/", caption="Processed by real background QueueWorker")
    )
    job_id = db.enqueue_job(post["id"], job_type="full_analysis")

    with _auth_client(app):
        assert completed_ev.wait(timeout=10.0)

    final_post = db.get_post(post["id"])
    assert final_post is not None
    assert final_post["status"] == "analyzed"
    assert db.get_post_jobs(post["id"])[0]["id"] == job_id
    assert db.get_post_jobs(post["id"])[0]["status"] == "completed"

