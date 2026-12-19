"""Phase 2B.1.4 regression tests: default DDGS search failure integrity, v3 invalidation, safe capture-only startup, and stale dashboard visibility."""

from __future__ import annotations

import logging
from pathlib import Path
import sys
import types
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.config import Settings
from app.db import Database
from app.models import PostCaptureRequest
from app.pipeline.checkpoints import STAGE_ALGORITHM_VERSIONS
from app.pipeline.factcheck import (
    SearchDependencyError,
    SearchDisabledError,
    execute_web_search,
    run_fact_check_pass,
    search_web_ddgs,
)
from app.pipeline.runner import run_post_analysis
from app.providers.mock import MockProvider
from app.providers.router import ProviderRouter


def _auth_client(app, token: str = "tok-2b14") -> TestClient:
    return TestClient(app, headers={"Authorization": f"Bearer {token}", "Host": "127.0.0.1:8765"})


def _install_fake_ddgs(monkeypatch, handler):
    """Installs a fake `ddgs` module with a controllable DDGS client context manager."""
    fake_mod = types.ModuleType("ddgs")

    class FakeDDGS:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def text(self, query: str, max_results: int = 4):
            return handler(query, max_results)

    fake_mod.DDGS = FakeDDGS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ddgs", fake_mod)


def test_default_ddgs_timeout_retry_and_unrelated_stage_reuse_via_pipeline(tmp_path: Path, monkeypatch, caplog):
    """
    Exercises the real default search_web_ddgs adapter through run_post_analysis:
    1) First analysis hits TimeoutError -> status='unavailable', NO completed factcheck checkpoint.
    2) Second analysis with DDGS recovered -> retries ONLY factcheck, yields status='checked',
       and reuses unrelated stages (media, OCR, vision, reconcile) without extra LLM calls.
    """
    img_dir = tmp_path / "img"
    img_dir.mkdir(parents=True)
    img_file = img_dir / "chart.jpg"
    Image.new("RGB", (24, 24), color=(30, 90, 140)).save(img_file, format="JPEG")

    vision_calls = 0
    reconcile_calls = 0
    factcheck_eval_calls = 0

    class TrackingMock(MockProvider):
        def generate(self, prompt: str, **kwargs):
            nonlocal vision_calls, reconcile_calls, factcheck_eval_calls
            if kwargs.get("image_paths"):
                vision_calls += 1
            elif "Evaluate claim" in prompt:
                factcheck_eval_calls += 1
            elif kwargs.get("expect_json"):
                reconcile_calls += 1
            return super().generate(prompt, **kwargs)

    db = Database(tmp_path / "fc_retry.db")
    db.init_schema()
    db.ensure_collection("News")
    db.ensure_collection("General")
    settings = Settings(
        db_path=str(tmp_path / "fc_retry.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        trusted_local_media_roots=[str(img_dir)],
        llm_provider="mock",
        embedding_backend="hash",
    )
    router = ProviderRouter(settings=settings, db=db, mock=TrackingMock())

    secret_claim = "City transit ridership rose 40 percent in 2025 according to SecretPrivateNoteReport."
    post, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/DDGSRETRY1/",
            caption=secret_claim,
            media_type="image",
            media_urls=[{"url": str(img_file), "kind": "image", "index": 0}],
            source="detail",
        )
    )

    search_attempts: list[str] = []
    should_timeout = {"flag": True}

    def ddgs_handler(query: str, max_results: int):
        search_attempts.append(query)
        if should_timeout["flag"]:
            raise TimeoutError("SENSITIVE_RAW_SEARCH_TIMEOUT_DETAIL")
        return [
            {
                "title": "Official Transit Annual Report 2025",
                "href": "https://example.gov/transit-2025",
                "body": "Official report shows 40% increase in city transit ridership.",
            }
        ]

    _install_fake_ddgs(monkeypatch, ddgs_handler)

    with caplog.at_level(logging.INFO):
        res1 = run_post_analysis(db, settings, router, post["id"], ocr_fn=lambda _p: "")

    assert len(search_attempts) == 1
    assert res1["fact_check_status"] == "unavailable"
    assert res1["fact_check_results"] == []
    stages1 = {s["key"]: s for s in res1["analysis_progress"]["stages"]}
    assert stages1["factcheck"]["status"] == "unavailable"
    assert "factcheck" not in db.get_stage_checkpoints(post["id"])
    # Do not log private claim text, raw search queries, or unsanitized exception strings
    assert "SecretPrivateNoteReport" not in caplog.text
    assert "SENSITIVE_RAW_SEARCH_TIMEOUT_DETAIL" not in caplog.text

    # Second analysis: search service now healthy -> MUST retry factcheck and reuse vision/reconcile checkpoints
    should_timeout["flag"] = False
    res2 = run_post_analysis(db, settings, router, post["id"], ocr_fn=lambda _p: "")

    assert len(search_attempts) == 2
    assert res2["fact_check_status"] == "checked"
    assert len(res2["fact_check_results"]) == 1
    assert res2["fact_check_results"][0]["verdict"] == "supported"
    assert vision_calls == 1
    assert reconcile_calls == 1
    assert factcheck_eval_calls == 1
    fc_cp = db.get_stage_checkpoints(post["id"]).get("factcheck")
    assert fc_cp is not None
    assert fc_cp["status"] == "completed"
    assert fc_cp["algorithm_version"] == STAGE_ALGORITHM_VERSIONS["factcheck"] == "3"


def test_default_ddgs_failure_modes_mixed_and_local_only(tmp_path: Path, monkeypatch):
    db = Database(tmp_path / "ddgs_modes.db")
    db.init_schema()
    settings = Settings(db_path=str(tmp_path / "ddgs_modes.db"), llm_provider="mock", embedding_backend="hash")
    router = ProviderRouter(settings=settings, db=db)

    claims = [
        "Solar energy output rose 35 percent in 2025.",
        "Wind capacity doubled across coastal grids in 2025.",
    ]

    # 1. Service unavailable (ConnectionError)
    _install_fake_ddgs(monkeypatch, lambda _q, _m: (_ for _ in ()).throw(ConnectionError("network down")))
    res_conn, st_conn = run_fact_check_pass(router, {"id": "p-conn"}, claims)
    assert st_conn == "unavailable" and res_conn == []

    # 2. HTTP rate limiting stops search storm immediately (only 1 call for 2 claims!)
    rl_calls = 0

    def rl_handler(_q, _m):
        nonlocal rl_calls
        rl_calls += 1
        raise RuntimeError("202 Ratelimit 429 Too Many Requests")

    _install_fake_ddgs(monkeypatch, rl_handler)
    res_rl, st_rl = run_fact_check_pass(router, {"id": "p-rl"}, claims)
    assert st_rl == "unavailable" and res_rl == []
    assert rl_calls == 1

    # 3. Malformed DDGS responses (None, string, missing href/url dict, non-dict list) -> status='failed'
    for bad_payload in (None, "not-a-list", [{"unexpected": 123}], ["raw-string"]):
        _install_fake_ddgs(monkeypatch, lambda _q, _m, p=bad_payload: p)
        res_bad, st_bad = run_fact_check_pass(router, {"id": "p-bad"}, claims[:1])
        assert st_bad == "failed" and res_bad == []

    # 4. Successful zero-result search -> genuine 'checked' unverifiable verdict
    _install_fake_ddgs(monkeypatch, lambda _q, _m: [])
    res_empty, st_empty = run_fact_check_pass(router, {"id": "p-empty"}, claims[:1])
    assert st_empty == "checked"
    assert len(res_empty) == 1 and res_empty[0]["verdict"] == "unverifiable"

    # 5. Mixed successful + failed searches -> partially_checked retaining valid claim
    call_idx = {"n": 0}

    def mixed_handler(_q, _m):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return [{"title": "Energy Report", "href": "https://example.org/energy", "body": "35% increase verified."}]
        raise TimeoutError("timed out on second claim")

    _install_fake_ddgs(monkeypatch, mixed_handler)
    res_mix, st_mix = run_fact_check_pass(router, {"id": "p-mix"}, claims)
    assert st_mix == "partially_checked"
    assert len(res_mix) == 1
    assert res_mix[0]["verdict"] == "supported"

    # 6. Local-only operation makes ZERO DDGS calls and search_web_ddgs refuses when local_only_mode=True
    local_calls = 0

    def fail_if_called(_q, _m):
        nonlocal local_calls
        local_calls += 1
        return []

    _install_fake_ddgs(monkeypatch, fail_if_called)
    res_loc, st_loc = run_fact_check_pass(router, {"id": "p-loc"}, claims, local_only_mode=True)
    assert st_loc == "skipped_local_only" and res_loc == []
    assert local_calls == 0
    with pytest.raises(SearchDisabledError):
        search_web_ddgs("Solar energy output rose 35 percent", local_only_mode=True)

    # 7. Missing dependency raises typed SearchDependencyError / outcome='dependency_missing'
    monkeypatch.setitem(sys.modules, "ddgs", None)
    with pytest.raises(SearchDependencyError):
        search_web_ddgs("Solar output claim")
    out_dep = execute_web_search("Solar output claim")
    assert out_dep.status == "dependency_missing"
    res_dep, st_dep = run_fact_check_pass(router, {"id": "p-dep"}, claims)
    assert st_dep == "unavailable" and res_dep == []


def test_historical_v2_checkpoint_invalidated_and_prior_valid_evidence_preserved(tmp_path: Path, monkeypatch):
    db = Database(tmp_path / "hist_v2.db")
    db.init_schema()
    settings = Settings(db_path=str(tmp_path / "hist_v2.db"), llm_provider="mock", embedding_backend="hash")
    router = ProviderRouter(settings=settings, db=db)

    claim = "City transit ridership rose 40 percent in 2025."
    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/HISTV2/", caption=claim))

    # First run completes all stages (including reconcile, collection, factcheck v3)
    _install_fake_ddgs(
        monkeypatch,
        lambda _q, _m: [{"title": "Transit Report", "href": "https://example.gov/report", "body": "40% increase confirmed"}],
    )
    first = run_post_analysis(db, settings, router, post["id"])
    assert first["fact_check_status"] == "checked"
    valid_fc = first["fact_check_results"]

    # Simulate legacy buggy v2 checkpoint in DB while keeping reconcile checkpoint intact
    db.upsert_stage_checkpoint(
        post_id=post["id"],
        stage_key="factcheck",
        input_fingerprint=db.get_stage_checkpoints(post["id"])["factcheck"]["input_fingerprint"],
        config_fingerprint=db.get_stage_checkpoints(post["id"])["factcheck"]["config_fingerprint"],
        algorithm_version="2",
        status="completed",
        output={"results": [{"claim": claim, "verdict": "unverifiable", "explanation": "legacy false empty", "sources": []}], "status": "checked"},
    )

    # Re-run when DDGS currently times out -> v2 invalidated, DDGS called, previous valid evidence preserved, no completed checkpoint cached!
    ddgs_calls = 0

    def timeout_handler(_q, _m):
        nonlocal ddgs_calls
        ddgs_calls += 1
        raise TimeoutError("timed out")

    _install_fake_ddgs(monkeypatch, timeout_handler)
    reconcile_calls = 0
    orig_gen = MockProvider.generate

    def spy_gen(self, prompt: str, **kwargs):
        nonlocal reconcile_calls
        if kwargs.get("operation") == "reconcile" or (kwargs.get("expect_json") and kwargs.get("operation") != "factcheck_evaluation"):
            reconcile_calls += 1
        return orig_gen(self, prompt, **kwargs)

    monkeypatch.setattr(MockProvider, "generate", spy_gen)

    db.begin_reanalysis_snapshot(post["id"])
    second = run_post_analysis(db, settings, router, post["id"])
    assert ddgs_calls == 1
    assert reconcile_calls == 0  # unrelated reconcile checkpoint NOT invalidated!
    assert second["fact_check_status"] == "unavailable"
    assert second["fact_check_results"] == valid_fc  # prior valid checked evidence preserved!
    assert "factcheck" not in db.get_stage_checkpoints(post["id"])


def test_capture_only_startup_leaves_preexisting_queued_job_undispatched(tmp_path: Path, monkeypatch):
    """
    Verifies guaranteed capture-only startup with ENABLE_BACKGROUND_WORKER=false:
    even with persisted analysis_paused=False and a pre-existing queued job,
    creating and entering the FastAPI lifespan makes ZERO provider dispatches while capture
    and dashboard APIs keep working.
    """
    from app.main import create_app

    db_file = tmp_path / "safe_startup.db"
    pre_db = Database(db_file)
    pre_db.init_schema()
    pre_db.set_analysis_paused(False)
    pre_post, _ = pre_db.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/PREQUEUED1/", caption="Pre-existing queued post")
    )
    pre_job_id = pre_db.enqueue_job(pre_post["id"], job_type="full_analysis")

    provider_calls = 0
    orig_gen = MockProvider.generate

    def counting_gen(self, prompt: str, **kwargs):
        nonlocal provider_calls
        provider_calls += 1
        return orig_gen(self, prompt, **kwargs)

    monkeypatch.setattr(MockProvider, "generate", counting_gen)

    settings = Settings(
        db_path=str(db_file),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=False,
        queue_poll_interval_seconds=0.05,
        api_token="tok-2b14",
    )
    app = create_app(settings)

    with _auth_client(app) as client:
        # Dashboard & worker state confirm worker_disabled override and zero dispatches
        ws = client.get("/dashboard/api/worker/state")
        assert ws.status_code == 200
        assert ws.json()["state"] == "worker_disabled"
        assert ws.json()["dispatch_allowed"] is False

        # Capturing new post & browsing dashboard summary/posts works cleanly
        cap = client.post("/posts/capture", json={"url": "https://www.instagram.com/p/NEWCAP1/", "caption": "Captured safely"})
        assert cap.status_code == 201
        summary = client.get("/dashboard/api/summary")
        assert summary.status_code == 200
        assert summary.json()["processing"]["state"] == "worker_disabled"
        assert summary.json()["post_counts"]["total"] == 2
        assert summary.json()["job_counts"]["queued"] == 2

        assert provider_calls == 0
        pre_jobs = app.state.db.get_post_jobs(pre_post["id"])
        assert len(pre_jobs) == 1
        assert pre_jobs[0]["id"] == pre_job_id
        assert pre_jobs[0]["status"] == "queued"


def test_dashboard_exposes_analysis_stale_in_list_and_detail_views(tmp_path: Path):
    from app.main import create_app

    settings = Settings(
        db_path=str(tmp_path / "dash_stale.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=False,
        api_token="tok-2b14",
    )
    app = create_app(settings)
    db: Database = app.state.db
    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/DASHSTALE/", caption="Initial v1 caption"))
    run_settings = settings.model_copy(update={"enable_background_worker": True})
    run_post_analysis(db, run_settings, ProviderRouter(settings=run_settings, db=db), post["id"])

    with _auth_client(app) as client:
        # Material caption update marks analysis_stale=True while preserving previous valid analysis
        up = client.post(
            "/posts/capture",
            json={"url": "https://www.instagram.com/p/DASHSTALE/", "caption": "Updated v2 caption requiring refresh.", "source": "detail"},
        )
        assert up.status_code == 201

        listed = client.get("/dashboard/api/posts").json()["items"]
        target = next(it for it in listed if it["id"] == post["id"])
        assert target["analysis_stale"] is True
        assert target["evidence_revision"] == 2
        assert target["analysis_evidence_revision"] == 1
        assert target["reanalysis_in_progress"] is True

        detail = client.get(f"/dashboard/api/posts/{post['id']}").json()
        assert detail["analysis_stale"] is True
        assert detail["previous_analysis"]["ai_summary"] is not None
