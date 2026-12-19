from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database, StaleLeaseError
from app.main import create_app
from app.models import PostCaptureRequest
from app.pipeline import factcheck as fc_mod
from app.pipeline.checkpoints import STAGE_ALGORITHM_VERSIONS
from app.pipeline.factcheck import evaluate_fact_check_pass
from app.pipeline.runner import run_post_analysis
from app.privacy import (
    DependencyPrivacyRevokedError,
    StaleEvidenceMidRunError,
    classify_post_privacy,
    ensure_outbound_dispatch_authorized,
)
from app.providers.gemini import GeminiProvider
from app.providers.mock import MockProvider
from app.providers.router import ProviderRouter


def _auth_client(app) -> TestClient:
    token = app.state.settings.api_token
    return TestClient(app, headers={"Authorization": f"Bearer {token}"})


def test_privacy_tag_confirmation_bypass_and_aliases_across_api_and_db(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "tag_privacy.db"
    settings = Settings(
        db_path=str(db_file),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="gemini",
        gemini_api_key="AIzaTagPrivacyTest",
        api_token="tag-privacy-token",
        embedding_backend="hash",
        enable_background_worker=False,
    )
    app = create_app(settings)
    db = app.state.db

    gemini_calls: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        gemini_calls.append(json.loads(req.content.decode("utf-8")))
        payload = {
            "about": "Public post summary",
            "content_type": "general",
            "summary": "Public summary",
            "tags": ["general"],
            "claims": [],
            "why_saved": "Saved",
            "suggested_collection": None,
            "confidence": 0.9,
            "signals_mismatch": False,
        }
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}], "usageMetadata": {"totalTokenCount": 15}},
        )

    run_settings = Settings(
        db_path=str(db_file),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="gemini",
        gemini_api_key="AIzaTagPrivacyTest",
        api_token="tag-privacy-token",
        embedding_backend="hash",
        enable_background_worker=True,
    )
    router = ProviderRouter(
        settings=run_settings,
        db=db,
        gemini=GeminiProvider(api_key="AIzaTagPrivacyTest", model="gemini-2.5-flash", client=httpx.Client(transport=httpx.MockTransport(handler))),
    )

    with _auth_client(app) as client:
        cap = client.post(
            "/posts/capture",
            json={"url": "https://www.instagram.com/p/TAG_BYPASS_1/", "caption": "SYNTHETIC_PRIVATE_TAG_CAPTION"},
        )
        assert cap.status_code == 201
        post_id = cap.json()["id"]
        assert cap.json()["privacy_revision"] == 1
        assert cap.json()["privacy_is_private"] is False

        # 1. Adding #private via PATCH must update durable privacy and privacy_revision
        r_priv = client.patch(f"/posts/{post_id}", json={"user_tags": ["#private"]})
        assert r_priv.status_code == 200
        assert r_priv.json()["privacy_is_private"] is True
        assert r_priv.json()["privacy_revision"] == 2
        assert r_priv.json()["user_tags"] == ["#private"]

        res_blocked = run_post_analysis(db, run_settings, router, post_id)
        assert gemini_calls == []
        assert res_blocked["status"] == "needs_review"

        # 2. Removing #private via PATCH {"user_tags": []} WITHOUT confirm_privacy_relaxation=true MUST FAIL 400
        r_bypass = client.patch(f"/posts/{post_id}", json={"user_tags": []})
        assert r_bypass.status_code == 400
        after_bypass = db.get_post(post_id)
        assert after_bypass["privacy_is_private"] is True
        assert after_bypass["privacy_revision"] == 2
        assert after_bypass["user_tags"] == ["#private"]

        # Subsequent analysis STILL sends zero Gemini calls
        run_post_analysis(db, run_settings, router, post_id)
        assert gemini_calls == []

        # Direct DB update_post_fields also refuses unconfirmed privacy-tag removal
        with pytest.raises(PermissionError):
            db.update_post_fields(post_id, {"user_tags": ["cooking"]})

        # Contradictory edit adding #private while setting is_private=false rejects 400
        r_conflict = client.patch(
            f"/posts/{post_id}",
            json={"user_tags": ["#private"], "is_private": False, "confirm_privacy_relaxation": True},
        )
        assert r_conflict.status_code == 400

        # Untrusted recapture cannot clear tag privacy either
        cap2 = client.post(
            "/posts/capture",
            json={"url": "https://www.instagram.com/p/TAG_BYPASS_1/", "raw_captured": {"likes": 99}},
        )
        assert cap2.status_code == 201
        assert cap2.json()["privacy_is_private"] is True

        # 3. Intentional authenticated relaxation with confirm_privacy_relaxation=true succeeds cleanly
        r_relax = client.patch(
            f"/posts/{post_id}",
            json={"user_tags": [], "confirm_privacy_relaxation": True},
        )
        assert r_relax.status_code == 200
        assert r_relax.json()["privacy_is_private"] is False
        assert r_relax.json()["privacy_revision"] == 3
        assert r_relax.json()["user_tags"] == []

        res_pub = run_post_analysis(db, run_settings, router, post_id)
        assert len(gemini_calls) == 1
        assert "SYNTHETIC_PRIVATE_TAG_CAPTION" in json.dumps(gemini_calls[0])
        assert res_pub["status"] == "analyzed"

        # 4. Private/sensitive tag aliases work identically across API & capture
        for alias_tag, expect_priv, expect_sens in (
            ("confidential", True, False),
            ("#personal_only", True, False),
            ("do_not_upload", True, False),
            ("#sensitive", False, True),
            ("personal_sensitive", False, True),
            ("#no_cloud_media", False, True),
        ):
            c_alias = client.post(
                "/posts/capture",
                json={"url": f"https://www.instagram.com/p/ALIAS_{alias_tag.strip('#')}/", "caption": "Alias check"},
            )
            aid = c_alias.json()["id"]
            p_add = client.patch(f"/posts/{aid}", json={"user_tags": [alias_tag]})
            assert p_add.status_code == 200
            assert p_add.json()["privacy_is_private"] is expect_priv
            assert p_add.json()["privacy_sensitive_media"] is expect_sens
            assert p_add.json()["privacy_revision"] == 2
            # Attempt unconfirmed clear
            p_clear_fail = client.patch(f"/posts/{aid}", json={"user_tags": ["unrelated"]})
            assert p_clear_fail.status_code == 400
            assert db.get_post(aid)["privacy_is_private"] is expect_priv
            assert db.get_post(aid)["privacy_sensitive_media"] is expect_sens


def test_related_post_privacy_dependencies_block_derived_search_and_publication(tmp_path: Path, monkeypatch):
    db = Database(tmp_path / "dep_privacy.db")
    db.init_schema()

    ddgs_queries: list[str] = []

    class FakeDDGS:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def text(self, query: str, max_results: int = 4):
            ddgs_queries.append(query)
            return [{"title": "Reference", "href": "https://example.org/ref", "body": "Verified snippet"}]

    import ddgs as ddgs_mod

    monkeypatch.setattr(ddgs_mod, "DDGS", FakeDDGS)

    gemini_prompts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        prompt_text = body["contents"][0]["parts"][0]["text"]
        gemini_prompts.append(prompt_text)
        if "Evaluate claim" in prompt_text:
            out = {"verdict": "supported", "explanation": "ok"}
        elif "B_SYNTHETIC_SUMMARY" in prompt_text:
            out = {
                "about": "Derived from B: B_SYNTHETIC_SUMMARY",
                "content_type": "news",
                "summary": "Summary mentioning B_SYNTHETIC_SUMMARY",
                "tags": ["news"],
                "claims": ["B_SYNTHETIC_CLAIM: metric rose 99 percent in 2025."],
                "why_saved": "Reference",
                "suggested_collection": None,
                "confidence": 0.92,
                "signals_mismatch": False,
            }
        else:
            out = {
                "about": "Clean post A without B",
                "content_type": "news",
                "summary": "Clean summary for A only",
                "tags": ["news"],
                "claims": [],
                "why_saved": "Reference",
                "suggested_collection": None,
                "confidence": 0.92,
                "signals_mismatch": False,
            }
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(out)}]}}], "usageMetadata": {"totalTokenCount": 25}},
        )

    settings = Settings(
        db_path=str(tmp_path / "dep_privacy.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="gemini",
        gemini_api_key="AIzaDepPrivacyTest",
        embedding_backend="hash",
    )
    router = ProviderRouter(
        settings=settings,
        db=db,
        gemini=GeminiProvider(api_key="AIzaDepPrivacyTest", model="gemini-2.5-flash", client=httpx.Client(transport=httpx.MockTransport(handler))),
    )

    post_b, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/DEP_B/", caption="Source B"))
    db.update_post_fields(post_b["id"], {"status": "analyzed", "ai_summary": "B_SYNTHETIC_SUMMARY"})
    b_loaded = db.get_post(post_b["id"])

    post_a, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/DEP_A/", caption="Public post A"))
    db.update_post_fields(post_a["id"], {"user_note": "LOCAL_NOTE_A_PRESERVED"})

    # Immediately after saving the reconcile checkpoint for A, mark B private!
    orig_upsert_cp = db.upsert_stage_checkpoint
    revoked_once = {"done": False}

    def hook_upsert_cp(**kwargs):
        res = orig_upsert_cp(**kwargs)
        if kwargs.get("post_id") == post_a["id"] and kwargs.get("stage_key") == "reconcile" and not revoked_once["done"]:
            revoked_once["done"] = True
            # Verify dependency metadata contains NO private text, only post_id + revisions
            deps = (kwargs.get("output") or {}).get("similar_post_dependencies") or []
            assert deps == [{"post_id": post_b["id"], "privacy_revision": 1, "evidence_revision": 1}]
            assert "B_SYNTHETIC_SUMMARY" not in json.dumps(deps)
            db.update_post_privacy(post_b["id"], is_private=True)
        return res

    monkeypatch.setattr(db, "upsert_stage_checkpoint", hook_upsert_cp)

    res_a = run_post_analysis(db, settings, router, post_a["id"], similar_posts_fn=lambda _p: [b_loaded])
    # External search MUST NOT receive B's synthetic claim!
    assert ddgs_queries == []
    assert "B_SYNTHETIC_CLAIM" not in json.dumps(ddgs_queries)
    assert "B_SYNTHETIC_SUMMARY" not in str(res_a.get("ai_summary") or "")
    assert res_a["status"] == "analyzed"
    assert res_a["user_note"] == "LOCAL_NOTE_A_PRESERVED"
    cps_a = db.get_stage_checkpoints(post_a["id"])
    assert cps_a["reconcile"]["output"]["similar_post_dependencies"] == []
    assert cps_a["reconcile"]["algorithm_version"] == STAGE_ALGORITHM_VERSIONS["reconcile"] == "4"

    # Also prove pre-saved checkpoints referencing a now-private B are NOT reused, and double-revocation settles in needs_review
    post_c, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/DEP_C/", caption="Public post C"))
    db.update_post_fields(post_c["id"], {"user_note": "LOCAL_NOTE_C_PRESERVED"})
    post_b2, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/DEP_B2/", caption="Source B2"))
    db.update_post_fields(post_b2["id"], {"status": "analyzed", "ai_summary": "B2_SUMMARY"})
    b2_loaded = db.get_post(post_b2["id"])
    post_b3, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/DEP_B3/", caption="Source B3"))
    db.update_post_fields(post_b3["id"], {"status": "analyzed", "ai_summary": "B3_SUMMARY"})
    b3_loaded = db.get_post(post_b3["id"])

    # Force a dependency revocation directly on publish_analysis_atomically on BOTH attempt 0 (b2) and attempt 1 (b3)
    orig_pub = db.publish_analysis_atomically
    pub_calls = {"n": 0}

    def hook_pub(*args, **kwargs):
        if args[0] == post_c["id"] and kwargs.get("expected_similar_dependencies"):
            pub_calls["n"] += 1
            if pub_calls["n"] == 1:
                db.update_post_privacy(post_b2["id"], is_private=True)
            else:
                db.update_post_privacy(post_b3["id"], is_private=True)
        return orig_pub(*args, **kwargs)

    monkeypatch.setattr(db, "publish_analysis_atomically", hook_pub)
    res_c = run_post_analysis(db, settings, router, post_c["id"], similar_posts_fn=lambda _p: [b2_loaded, b3_loaded])
    assert res_c["status"] == "needs_review"
    assert res_c["user_note"] == "LOCAL_NOTE_C_PRESERVED"
    assert "B2_SUMMARY" not in str(res_c.get("ai_summary") or "")
    assert "B3_SUMMARY" not in str(res_c.get("ai_summary") or "")
    # Tainted derived checkpoints purged
    cps_c = db.get_stage_checkpoints(post_c["id"])
    assert "reconcile" not in cps_c
    assert "factcheck" not in cps_c

    # Prove stale checkpoint with now-private dependency B3 is NEVER reused even on a direct subsequent run
    db.upsert_stage_checkpoint(
        post_id=post_a["id"],
        stage_key="reconcile",
        input_fingerprint="any",
        config_fingerprint="any",
        algorithm_version=STAGE_ALGORITHM_VERSIONS["reconcile"],
        status="completed",
        output={
            "about": "Stale B3 derived",
            "content_type": "news",
            "summary": "B3_STALE_CP_SUMMARY",
            "tags": ["news"],
            "claims": ["B3_STALE_CLAIM"],
            "why_saved": "Saved",
            "suggested_collection": None,
            "confidence": 0.9,
            "signals_mismatch": False,
            "similar_post_dependencies": [{"post_id": post_b3["id"], "privacy_revision": 1, "evidence_revision": 1}],
        },
    )
    res_a2 = run_post_analysis(db, settings, router, post_a["id"])
    assert "B3_STALE_CP_SUMMARY" not in str(res_a2.get("ai_summary") or "")
    assert ddgs_queries == []


def test_stale_evidence_dispatch_blocked_at_gemini_preflight_fallback_and_search(tmp_path: Path, monkeypatch):
    db = Database(tmp_path / "stale_dispatch.db")
    db.init_schema()

    http_bodies: list[str] = []
    ddgs_queries: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = req.content.decode("utf-8")
        http_bodies.append(body)
        payload = {
            "about": "Updated analysis",
            "content_type": "news",
            "summary": "Analyzed latest caption cleanly",
            "tags": ["news"],
            "claims": [],
            "why_saved": "Saved",
            "suggested_collection": None,
            "confidence": 0.93,
            "signals_mismatch": False,
        }
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}], "usageMetadata": {"totalTokenCount": 20}},
        )

    settings = Settings(
        db_path=str(tmp_path / "stale_dispatch.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="gemini",
        gemini_api_key="AIzaStaleDispatchTest",
        embedding_backend="hash",
    )
    gemini = GeminiProvider(api_key="AIzaStaleDispatchTest", model="gemini-2.5-flash", client=httpx.Client(transport=httpx.MockTransport(handler)))
    router = ProviderRouter(settings=settings, db=db, gemini=gemini)

    post, _ = db.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/STALE_PREFLIGHT/", caption="OLD_CAPTION_MUST_NOT_REACH_GEMINI")
    )
    db.update_post_fields(post["id"], {"user_note": "KEEP_NOTE"})
    assert post["evidence_revision"] == 1

    # Intercept right before GeminiProvider executes preflight_check (after prompt is already built!)
    orig_gem_gen = gemini.generate
    triggered = {"done": False}

    def hook_gem_gen(prompt: str, **kwargs):
        if not triggered["done"]:
            triggered["done"] = True
            db.upsert_captured_post(
                PostCaptureRequest(
                    url="https://www.instagram.com/p/STALE_PREFLIGHT/",
                    caption="NEW_CAPTION_SHOULD_RUN_NEXT",
                )
            )
        return orig_gem_gen(prompt, **kwargs)

    monkeypatch.setattr(gemini, "generate", hook_gem_gen)

    res_aborted = run_post_analysis(db, settings, router, post["id"])
    # 0 HTTP requests reached Gemini with old caption!
    assert http_bodies == []
    assert res_aborted["status"] == "pending_analysis"
    assert res_aborted["analysis_stale"] is True
    assert res_aborted["evidence_revision"] == 2
    assert res_aborted["last_error"] is None
    assert res_aborted["user_note"] == "KEEP_NOTE"
    assert db.list_active_provider_suspensions() == []
    blocked_events = [e for e in db.get_post_provider_events(post["id"]) if e["outcome"] == "blocked"]
    assert blocked_events and blocked_events[0]["error_category"] == "stale_evidence"

    # Follow-up refresh job now runs cleanly with NEW_CAPTION_SHOULD_RUN_NEXT
    res_fresh = run_post_analysis(db, settings, router, post["id"])
    assert len(http_bodies) == 1
    assert "OLD_CAPTION_MUST_NOT_REACH_GEMINI" not in http_bodies[0]
    assert "NEW_CAPTION_SHOULD_RUN_NEXT" in http_bodies[0]
    assert res_fresh["status"] == "analyzed"
    assert res_fresh["analysis_stale"] is False
    assert res_fresh["evidence_revision"] == 2
    assert res_fresh["analysis_evidence_revision"] == 2

    # Verify fail-closed missing record, stale lease, and stale evidence before search
    with pytest.raises(StaleEvidenceMidRunError):
        ensure_outbound_dispatch_authorized(
            db,
            settings,
            post_id="nonexistent-post-id",
            operation="reconciliation",
            require_post_record=True,
        )

    lease = db.acquire_direct_job_lease(post["id"], worker_id="w1", lease_seconds=60)
    db.reschedule_job(
        lease.job_id,
        "2026-12-20T00:00:00+00:00",
        "released",
        claim_token=lease.claim_token,
        claim_generation=lease.claim_generation,
    )
    with pytest.raises(StaleLeaseError):
        router.generate("Should block on stale lease", post_id=post["id"], operation="reconciliation", job_lease=lease)
    assert len(http_bodies) == 1

    # Stale evidence before web_search aborts before calling search_fn
    with pytest.raises(StaleEvidenceMidRunError):
        evaluate_fact_check_pass(
            router,
            db.get_post(post["id"]),
            ["Earth orbits the Sun every 365 days."],
            settings=settings,
            expected_evidence_revision=1,  # current is 2!
            search_fn=lambda q: ddgs_queries.append(q) or [],
        )
    assert ddgs_queries == []

    # Fallback path (auto -> ollama) also runs preflight and blocks stale evidence cleanly!
    class CountingOllama(MockProvider):
        name = "ollama"
        called = 0

        def generate(self, prompt: str, **kwargs):
            self.called += 1
            return super().generate(prompt, **kwargs)

    fallback_ollama = CountingOllama()
    auto_settings = Settings(
        db_path=str(tmp_path / "stale_dispatch.db"),
        llm_provider="auto",
        gemini_api_key="AIzaStaleDispatchTest",
        ollama_fallback_enabled=True,
        ollama_enabled=True,
    )
    auto_router = ProviderRouter(settings=auto_settings, db=db, gemini=gemini, ollama=fallback_ollama)
    with pytest.raises(StaleEvidenceMidRunError):
        auto_router.generate(
            "Fallback stale check",
            post_id=post["id"],
            operation="reconciliation",
            expected_evidence_revision=1,
        )
    assert fallback_ollama.called == 0


def test_atomic_combined_patch_edits_succeed_and_rollback_cleanly_on_rejection(tmp_path: Path):
    settings = Settings(
        db_path=str(tmp_path / "atomic_patch.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        api_token="atomic-patch-token",
        embedding_backend="hash",
        enable_background_worker=False,
    )
    app = create_app(settings)
    db = app.state.db

    with _auth_client(app) as client:
        cap = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/ATOMIC_PATCH_1/",
                "caption": "Atomic edit test",
                "raw_captured": {"is_private": True},
            },
        )
        assert cap.status_code == 201
        post_id = cap.json()["id"]

        # Seed initial user edits + collection
        r_seed = client.patch(
            f"/posts/{post_id}",
            json={
                "user_note": "ORIG_NOTE",
                "user_reason": "ORIG_REASON",
                "user_tags": ["orig"],
                "final_collection": "OrigCol",
            },
        )
        assert r_seed.status_code == 200
        before = db.get_post(post_id)
        before_history_cnt = len(before["correction_history"])
        before_cols = {c["name"] for c in db.list_collections()}

        # Rejected combined edit: unconfirmed is_private=false + ordinary fields -> MUST abort ALL changes atomically
        r_reject = client.patch(
            f"/posts/{post_id}",
            json={
                "user_note": "SYNTHETIC_EDIT",
                "user_reason": "SHOULD_NOT_SAVE",
                "user_tags": ["rejected-tag"],
                "final_collection": "NewAtomicColShouldNotExist",
                "is_private": False,
            },
        )
        assert r_reject.status_code == 400

        after_reject = db.get_post(post_id)
        assert after_reject["user_note"] == "ORIG_NOTE"
        assert after_reject["user_reason"] == "ORIG_REASON"
        assert after_reject["user_tags"] == ["orig"]
        assert after_reject["final_collection"] == "OrigCol"
        assert after_reject["privacy_is_private"] is True
        assert after_reject["privacy_revision"] == before["privacy_revision"]
        assert after_reject["edit_revision"] == before["edit_revision"]
        assert len(after_reject["correction_history"]) == before_history_cnt
        assert {c["name"] for c in db.list_collections()} == before_cols

        # Confirmed combined edit: commits all fields, collection, relaxation, revisions, and history atomically
        r_ok = client.patch(
            f"/posts/{post_id}",
            json={
                "user_note": "ACCEPTED_EDIT",
                "user_reason": "Confirmed relaxation reason",
                "user_tags": ["public-ok"],
                "final_collection": "AcceptedCol",
                "is_private": False,
                "confirm_privacy_relaxation": True,
            },
        )
        assert r_ok.status_code == 200
        after_ok = db.get_post(post_id)
        assert after_ok["user_note"] == "ACCEPTED_EDIT"
        assert after_ok["user_reason"] == "Confirmed relaxation reason"
        assert after_ok["user_tags"] == ["public-ok"]
        assert after_ok["final_collection"] == "AcceptedCol"
        assert after_ok["privacy_is_private"] is False
        assert after_ok["privacy_revision"] == before["privacy_revision"] + 1
        assert after_ok["edit_revision"] == before["edit_revision"] + 1
        assert len(after_ok["correction_history"]) == before_history_cnt + 1
        assert "AcceptedCol" in {c["name"] for c in db.list_collections()}
