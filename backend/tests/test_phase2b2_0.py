"""Phase 2B.2.0 regression tests: DDGS search correctness, provider-scoped budgets, and outbound cloud privacy."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import httpx
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.budget import ensure_llm_budget, get_budget_status
from app.config import Settings
from app.containment import AnalysisDispatchBlockedError
from app.db import Database
from app.main import create_app
from app.models import PostCaptureRequest
from app.pipeline.checkpoints import STAGE_ALGORITHM_VERSIONS
from app.pipeline.factcheck import (
    SearchMalformedResponseError,
    execute_web_search,
    run_fact_check_pass,
    search_web_ddgs,
)
from app.pipeline.reconcile import build_reconciliation_prompt, reconcile_post_signals
from app.pipeline.runner import run_post_analysis
from app.privacy import OutboundPrivacyPolicy, sanitize_search_query
from app.providers.base import BudgetExceededError, ProviderUnavailableError
from app.providers.gemini import GeminiProvider
from app.providers.ollama import OllamaProvider
from app.providers.router import ProviderRouter


def _install_ddgs_with_exceptions(monkeypatch, handler):
    fake_mod = types.ModuleType("ddgs")
    fake_exc_mod = types.ModuleType("ddgs.exceptions")

    class DDGSException(Exception):
        pass

    class RatelimitException(DDGSException):
        pass

    class TimeoutException(DDGSException):
        pass

    DDGSException.__module__ = "ddgs.exceptions"
    RatelimitException.__module__ = "ddgs.exceptions"
    TimeoutException.__module__ = "ddgs.exceptions"

    fake_exc_mod.DDGSException = DDGSException  # type: ignore[attr-defined]
    fake_exc_mod.RatelimitException = RatelimitException  # type: ignore[attr-defined]
    fake_exc_mod.TimeoutException = TimeoutException  # type: ignore[attr-defined]
    fake_mod.DDGSException = DDGSException  # type: ignore[attr-defined]

    class FakeDDGS:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def text(self, query: str, max_results: int = 4):
            return handler(query, max_results, fake_exc_mod)

    fake_mod.DDGS = FakeDDGS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ddgs", fake_mod)
    monkeypatch.setitem(sys.modules, "ddgs.exceptions", fake_exc_mod)


# ---------------------------------------------------------------------------
# 1. DDGS 9.16.1 compatibility & strict result URL/field validation
# ---------------------------------------------------------------------------


def test_ddgs_legitimate_no_results_vs_ambiguous_failures(tmp_path: Path, monkeypatch):
    db = Database(tmp_path / "ddgs.db")
    db.init_schema()
    settings = Settings(db_path=str(tmp_path / "ddgs.db"), llm_provider="mock", embedding_backend="hash")
    router = ProviderRouter(settings=settings, db=db)

    # Exact ddgs DDGSException("No results found.") -> clean empty result -> checked unverifiable
    _install_ddgs_with_exceptions(
        monkeypatch,
        lambda _q, _m, ex: (_ for _ in ()).throw(ex.DDGSException("No results found.")),
    )
    assert search_web_ddgs("rare claim") == []
    out_empty = execute_web_search("rare claim")
    assert out_empty.status == "ok_empty" and out_empty.results == []
    fc_res, fc_status = run_fact_check_pass(router, {"id": "p-empty"}, ["Rare deep sea species weighs 410kg in 2026."])
    assert fc_status == "checked"
    assert len(fc_res) == 1 and fc_res[0]["verdict"] == "unverifiable"

    # Ambiguous DDGSException mentioning "No results" along with upstream failure MUST still fail!
    _install_ddgs_with_exceptions(
        monkeypatch,
        lambda _q, _m, ex: (_ for _ in ()).throw(ex.DDGSException("502 Bad Gateway: No results found.")),
    )
    assert execute_web_search("rare claim").status == "service_unavailable"

    # Arbitrary non-DDGS exception with "No results found." MUST still fail!
    _install_ddgs_with_exceptions(
        monkeypatch,
        lambda _q, _m, _ex: (_ for _ in ()).throw(RuntimeError("No results found.")),
    )
    assert execute_web_search("rare claim").status == "service_unavailable"

    # Subclasses TimeoutException / RatelimitException map accurately even if text mentions no results
    _install_ddgs_with_exceptions(
        monkeypatch,
        lambda _q, _m, ex: (_ for _ in ()).throw(ex.TimeoutException("No results found after timeout")),
    )
    assert execute_web_search("rare claim").status == "timeout"

    _install_ddgs_with_exceptions(
        monkeypatch,
        lambda _q, _m, ex: (_ for _ in ()).throw(ex.RatelimitException("429 ratelimit")),
    )
    assert execute_web_search("rare claim").status == "rate_limited"


def test_ddgs_strict_url_field_validation_and_dedup(monkeypatch):
    # Mixed payload drops unsafe javascript:/data:/malformed URLs, normalizes whitespace, deduplicates canonical URL
    _install_ddgs_with_exceptions(
        monkeypatch,
        lambda _q, _m, _ex: [
            {"title": "Bad JS", "href": "javascript:alert(1)", "body": "evil"},
            {"title": "Bad Data", "href": "data:text/html,hi", "body": "evil2"},
            {"title": "No Host", "href": "https:///missing", "body": "evil3"},
            {"title": "  Official   Report\n2025 ", "href": "https://Example.GOV/report?id=1#top", "body": " 40%\nverified  "},
            {"title": "Dup Fragment", "href": "HTTPS://example.gov/report?id=1#bottom", "body": "duplicate"},
        ],
    )
    out = execute_web_search("transit ridership 2025")
    assert out.status == "ok_results"
    assert len(out.results) == 1
    assert out.results[0]["title"] == "Official Report 2025"
    assert out.results[0]["snippet"] == "40% verified"

    # Non-string title/snippet must fail as malformed_response
    for bad_row in (
        [{"title": 123, "href": "https://example.org/a", "body": "ok"}],
        [{"title": "ok", "href": "https://example.org/a", "body": ["bad", "list"]}],
        [{"title": "unsafe only", "href": "javascript:alert(1)", "body": "x"}],
        [{"title": "single-label host", "href": "http://intranet/only", "body": "x"}],
    ):
        _install_ddgs_with_exceptions(monkeypatch, lambda _q, _m, _ex, rows=bad_row: rows)
        with pytest.raises(SearchMalformedResponseError):
            search_web_ddgs("test")
        assert execute_web_search("test").status == "malformed_response"


# ---------------------------------------------------------------------------
# 2. Provider-scoped budget accounting & dashboard/stats consistency
# ---------------------------------------------------------------------------


def test_cloud_vs_mock_and_ollama_budget_separation_and_history(tmp_path: Path):
    db = Database(tmp_path / "budget_scope.db")
    db.init_schema()

    # Historical mixed usage rows in usage_ledger (preserved intact)
    db.record_usage("mock", "mock-reconcile-1", tokens_used=950, requests_count=5, post_id="hist1")
    db.record_usage("ollama", "qwen2.5vl:7b", tokens_used=800, requests_count=4, post_id="hist2")
    db.record_usage("gemini", "gemini-3.8-flash", tokens_used=120, requests_count=1, post_id="hist3")

    settings = Settings(
        db_path=str(tmp_path / "budget_scope.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        api_token="scope-token",
        llm_provider="gemini",
        gemini_api_key="AIzaFakeBudgetTestKey",
        ollama_fallback_enabled=False,
        enable_background_worker=False,
        monthly_request_budget=2,
        monthly_token_budget=1000,
    )

    # Only Gemini counts against the cloud monthly budget! (1/2 reqs, 120/1000 toks)
    status = get_budget_status(db, settings)
    assert status.monthly_requests_used == 1
    assert status.monthly_tokens_used == 120
    assert status.local_requests_used == 4 and status.local_tokens_used == 800
    assert status.mock_requests_used == 5 and status.mock_tokens_used == 950
    assert status.total_llm_requests_used == 10 and status.total_llm_tokens_used == 1870
    assert status.llm_budget_remaining is True

    # Even if mock/ollama had huge usage above caps, cloud budget only enforces cloud Gemini
    dispatch_settings = settings.model_copy(update={"enable_background_worker": True})
    ensure_llm_budget(db, dispatch_settings, target_provider="gemini")
    ensure_llm_budget(db, dispatch_settings, target_provider="mock")
    ensure_llm_budget(db, dispatch_settings, target_provider="ollama")

    # Worker-disabled ENV override still blocks all dispatches cleanly
    with pytest.raises(AnalysisDispatchBlockedError):
        ProviderRouter(settings=settings, db=db).generate("blocked by worker disabled")

    def gemini_ok(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}], "usageMetadata": {"totalTokenCount": 80}},
        )

    gemini_client = httpx.Client(transport=httpx.MockTransport(gemini_ok))
    gem_router = ProviderRouter(
        settings=dispatch_settings,
        db=db,
        gemini=GeminiProvider(api_key="AIzaFakeBudgetTestKey", client=gemini_client),
    )
    assert gem_router.generate("2nd cloud call").provider == "gemini"
    with pytest.raises(BudgetExceededError):
        gem_router.generate("3rd cloud call hits request limit=2")

    # Mock and Ollama routers still operate cleanly when Gemini budget is exhausted
    mock_router = ProviderRouter(settings=dispatch_settings.model_copy(update={"llm_provider": "mock"}), db=db)
    assert mock_router.generate("mock still allowed").provider == "mock"

    def ollama_ok(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "local ok"}, "prompt_eval_count": 5, "eval_count": 5})

    ollama_router = ProviderRouter(
        settings=dispatch_settings.model_copy(update={"llm_provider": "ollama"}),
        db=db,
        ollama=OllamaProvider(client=httpx.Client(transport=httpx.MockTransport(ollama_ok))),
    )
    assert ollama_router.generate("local ollama still allowed").provider == "ollama"

    # Containment controls (disabled worker / paused) remain highest priority over all providers
    paused_db = Database(tmp_path / "paused.db")
    paused_db.init_schema()
    paused_db.set_analysis_paused(True, reason="Maintenance test")
    with pytest.raises(AnalysisDispatchBlockedError):
        ProviderRouter(settings=dispatch_settings.model_copy(update={"llm_provider": "mock"}), db=paused_db).generate("blocked")

    # Historical ledger rows untouched + /stats matches /dashboard/api/summary budget accounting identically
    app = create_app(settings)
    with TestClient(app, headers={"Authorization": "Bearer scope-token", "Host": "127.0.0.1:8765"}) as client:
        st_json = client.get("/stats").json()
        sum_budget = client.get("/dashboard/api/summary").json()["budget"]
        for key in (
            "budget_scope",
            "monthly_requests_used",
            "monthly_request_budget",
            "monthly_requests_remaining",
            "monthly_tokens_used",
            "monthly_token_budget",
            "monthly_tokens_remaining",
            "llm_budget_remaining",
            "local_requests_used",
            "local_tokens_used",
            "mock_requests_used",
            "mock_tokens_used",
            "total_llm_requests_used",
            "total_llm_tokens_used",
        ):
            assert st_json[key] == sum_budget[key]
        assert sum_budget["monthly_requests_used"] == 2
        assert sum_budget["llm_budget_remaining"] is False


# ---------------------------------------------------------------------------
# 3. Cloud privacy boundary, similar-post privacy & local personalization
# ---------------------------------------------------------------------------


def test_outbound_cloud_privacy_boundary_prompts_search_and_sensitive_media(tmp_path: Path, monkeypatch):
    db = Database(tmp_path / "privacy.db")
    db.init_schema()
    db.ensure_collection("Studio Lighting")
    db.ensure_collection("General")

    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True)
    img_file = img_dir / "private_doc.jpg"
    Image.new("RGB", (32, 32), color=(90, 90, 120)).save(img_file, format="JPEG")

    sent_payloads: list[dict] = []

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_payloads.append(body)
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
                                            "about": "Studio product photography breakdown.",
                                            "content_type": "tutorial",
                                            "summary": "Overview of softbox setup and light angles.",
                                            "tags": ["lighting", "tutorial"],
                                            "claims": ["Softbox diffusers scatter light evenly across 60cm frames."],
                                            "why_saved": "Reference for studio setup",
                                            "suggested_collection": "General",
                                            "propose_new_collection": False,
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
                "usageMetadata": {"totalTokenCount": 90},
            },
        )

    settings = Settings(
        db_path=str(tmp_path / "privacy.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        trusted_local_media_roots=[str(img_dir)],
        llm_provider="gemini",
        gemini_api_key="AIzaFakePrivacyTestKey",
        embedding_backend="hash",
    )
    gemini = GeminiProvider(api_key="AIzaFakePrivacyTestKey", client=httpx.Client(transport=httpx.MockTransport(gemini_handler)))
    router = ProviderRouter(settings=settings, db=db, gemini=gemini)

    # Prior analyzed post carrying sensitive personal notes
    prior, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/PRIOR_SECRET/",
            author="prior_creator_handle",
            caption="Studio softbox setup tips",
            media_type="image",
        )
    )
    db.update_post_fields(
        prior["id"],
        {
            "status": "analyzed",
            "ai_summary": "Studio softbox guide for @friend_handle via https://private.example.org/secret",
            "final_collection": "Studio Lighting",
            "user_note": "PRIVATE_SIMILAR_NOTE_SENTINEL",
            "user_reason": "PRIVATE_SIMILAR_REASON_SENTINEL",
            "user_tags": ["my-secret-tag"],
        },
    )
    prior_loaded = db.get_post(prior["id"])

    # Target post carrying sensitive user notes, identifying author/URL/comments, and sensitive media marker
    post, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/TARGET_PRIVATE_URL/",
            author="PRIVATE_AUTHOR_SENTINEL",
            caption="LED key light demonstration with @another_person and contactme@private.example.com https://signed.cdninstagram.com/secret?sig=abc",
            hashtags=["lighting"],
            top_comments=[
                {"author": "COMMENTER_ONE", "text": "Awesome tip @tagged_friend check https://evil.test/x"},
                {"author": "COMMENTER_TWO", "text": "Comment two"},
                {"author": "COMMENTER_THREE", "text": "Comment three"},
                {"author": "COMMENTER_FOUR", "text": "Should be truncated out by max_comments=3"},
            ],
            media_type="image",
            media_urls=[{"url": str(img_file), "kind": "image", "index": 0}],
            raw_captured={"sensitive_media": True},
        )
    )
    db.update_post_fields(
        post["id"],
        {
            "user_note": "MY_PERSONAL_SECRET_NOTE_SENTINEL",
            "user_reason": "MY_PRIVATE_SAVE_REASON_SENTINEL",
            "user_tags": ["studio", "lighting", "private-tag-sentinel"],
        },
    )

    search_queries_seen: list[str] = []

    def ddgs_spy(query: str, max_results: int, ex_mod):
        search_queries_seen.append(query)
        return []

    _install_ddgs_with_exceptions(monkeypatch, ddgs_spy)

    analyzed = run_post_analysis(
        db,
        settings,
        router,
        post["id"],
        ocr_fn=lambda _p: "Email user@example.org about MY_PERSONAL_SECRET_NOTE_SENTINEL",
        similar_posts_fn=lambda _p: [prior_loaded],
    )

    # Sensitive media upload skipped cleanly; reconcile still runs using local OCR/caption
    assert "visual_privacy_restricted" in analyzed["unavailable_layers"]
    assert analyzed["user_note"] == "MY_PERSONAL_SECRET_NOTE_SENTINEL"
    assert analyzed["user_reason"] == "MY_PRIVATE_SAVE_REASON_SENTINEL"
    assert analyzed["suggested_collection"] == "Studio Lighting"
    assert db.get_stage_checkpoints(post["id"])["reconcile"]["algorithm_version"] == STAGE_ALGORITHM_VERSIONS["reconcile"] == "2"

    # Verify zero sensitive sentinels or identifying metadata in ANY outbound Gemini JSON payload
    all_outbound_json = json.dumps(sent_payloads)
    for forbidden in (
        "MY_PERSONAL_SECRET_NOTE_SENTINEL",
        "MY_PRIVATE_SAVE_REASON_SENTINEL",
        "private-tag-sentinel",
        "PRIVATE_SIMILAR_NOTE_SENTINEL",
        "PRIVATE_SIMILAR_REASON_SENTINEL",
        "TARGET_PRIVATE_URL",
        "PRIVATE_AUTHOR_SENTINEL",
        "COMMENTER_ONE",
        "COMMENTER_FOUR",
        "truncated out by max_comments",
        "@another_person",
        "@tagged_friend",
        "@friend_handle",
        "contactme@private.example.com",
        "signed.cdninstagram.com",
        "private.example.org",
    ):
        assert forbidden not in all_outbound_json
    assert "#lighting" in all_outbound_json or "Hashtags: lighting" in all_outbound_json
    # Image binary must NOT have been uploaded when sensitive_media=True
    assert "inlineData" not in all_outbound_json

    # Search queries exclude private annotations even if present in claim text
    assert all("MY_PERSONAL_SECRET_NOTE_SENTINEL" not in q for q in search_queries_seen)
    assert sanitize_search_query(
        "Check @someone https://cdninstagram.com/secret MY_PRIVATE_SAVE_REASON_SENTINEL earth rotates",
        post | {"user_reason": "MY_PRIVATE_SAVE_REASON_SENTINEL"},
    ) == "Check earth rotates"

    # On a clean post without echoed sentinel in OCR, editing local user_note triggers local
    # collection personalization ONLY without another cloud reconcile call
    clean_post, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/CLEAN_LOCAL_EDIT/",
            author="clean_author",
            caption="Studio lighting reflector demo",
            media_type="image",
        )
    )
    run_post_analysis(
        db,
        settings,
        router,
        clean_post["id"],
        ocr_fn=lambda _p: "Softbox studio reflector specs",
        similar_posts_fn=lambda _p: [prior_loaded],
    )
    before_calls = len(sent_payloads)
    db.update_post_fields(
        clean_post["id"],
        {"user_note": "studio lighting wishlist note", "user_tags": ["lighting"]},
        increment_edit_revision=True,
    )
    re_run = run_post_analysis(
        db,
        settings,
        router,
        clean_post["id"],
        ocr_fn=lambda _p: "Softbox studio reflector specs",
        similar_posts_fn=lambda _p: [prior_loaded],
    )
    assert len(sent_payloads) == before_calls
    assert re_run["user_note"] == "studio lighting wishlist note"
    assert re_run["suggested_collection"] == "Studio Lighting"


def test_local_only_mode_blocks_external_llm_and_search(tmp_path: Path, monkeypatch):
    db = Database(tmp_path / "loc.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "loc.db"),
        llm_provider="gemini",
        gemini_api_key="AIzaShouldNotLeave",
        local_only_mode=True,
        ollama_fallback_enabled=False,
    )
    called = {"ddgs": 0}
    _install_ddgs_with_exceptions(monkeypatch, lambda _q, _m, _ex: called.__setitem__("ddgs", called["ddgs"] + 1) or [])

    router = ProviderRouter(settings=settings, db=db)
    with pytest.raises(ProviderUnavailableError):
        router.generate("should never dispatch externally")

    res, status = run_fact_check_pass(router, {"id": "p-local"}, ["Transit rose 40 percent in 2025."], local_only_mode=True)
    assert status == "skipped_local_only" and res == []
    assert called["ddgs"] == 0

    # Prompt policy allows opt-in only explicitly
    default_prompt = build_reconciliation_prompt(
        {"url": "https://instagram.com/p/X", "author": "creator", "user_note": "SECRET_NOTE"},
        ocr_text="",
        transcript="",
        audio_classification="none",
        visual_descriptions=[],
        existing_collections=["General"],
    )
    assert "SECRET_NOTE" not in default_prompt
    opt_in_prompt = build_reconciliation_prompt(
        {"url": "https://instagram.com/p/X", "author": "creator", "user_note": "OPTED_IN_NOTE"},
        ocr_text="",
        transcript="",
        audio_classification="none",
        visual_descriptions=[],
        existing_collections=["General"],
        privacy_policy=OutboundPrivacyPolicy(share_personal_annotations=True, share_identifying_metadata=True),
    )
    assert "OPTED_IN_NOTE" in opt_in_prompt
