"""Phase 2B.2.0B deterministic regression tests: durable privacy persistence and concurrent revocation."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys
import threading
import types

import httpx
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.config import Settings
from app.db import Database
from app.main import create_app
from app.models import PostCaptureRequest
from app.pipeline.runner import run_post_analysis
from app.providers.gemini import GeminiProvider
from app.providers.router import ProviderRouter


def _install_ddgs_handler(monkeypatch, handler):
    fake_mod = types.ModuleType("ddgs")
    fake_exc_mod = types.ModuleType("ddgs.exceptions")

    class DDGSException(Exception):
        pass

    DDGSException.__module__ = "ddgs.exceptions"
    fake_exc_mod.DDGSException = DDGSException  # type: ignore[attr-defined]
    fake_mod.DDGSException = DDGSException  # type: ignore[attr-defined]

    class FakeDDGS:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def text(self, query: str, max_results: int = 4):
            return handler(query, max_results)

    fake_mod.DDGS = FakeDDGS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ddgs", fake_mod)
    monkeypatch.setitem(sys.modules, "ddgs.exceptions", fake_exc_mod)


# ---------------------------------------------------------------------------
# 1. Durable privacy persistence across recaptures, conflicts & restarts
# ---------------------------------------------------------------------------


def test_recapture_preserves_private_and_sensitive_across_engagement_conflicts_and_restarts(tmp_path: Path):
    db_path = tmp_path / "durable_priv.db"
    outbound_requests: list[dict] = []

    def gemini_handler(req: httpx.Request) -> httpx.Response:
        outbound_requests.append(json.loads(req.content.decode("utf-8")))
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
                                            "about": "Public topic",
                                            "content_type": "general",
                                            "summary": "Public summary",
                                            "tags": ["public"],
                                            "claims": [],
                                            "why_saved": "Saved",
                                            "suggested_collection": None,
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
                "usageMetadata": {"totalTokenCount": 40},
            },
        )

    settings = Settings(
        db_path=str(db_path),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        api_token="tok-priv-persist",
        llm_provider="gemini",
        gemini_api_key="AIzaFakeDurableTestKey",
        enable_background_worker=False,
        embedding_backend="hash",
    )
    app = create_app(settings)
    with TestClient(app, headers={"Authorization": "Bearer tok-priv-persist", "Host": "127.0.0.1:8765"}) as client:
        # Case A: Private post followed by engagement-only {"likes": 7}, empty {}, and conflicting {"is_private": false, "privacy": "public"}
        c1 = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/DURABLE_PRIV1/",
                "caption": "SECRET_PRIVATE_CAPTION_DO_NOT_LEAK",
                "raw_captured": {"is_private": True},
            },
        )
        assert c1.status_code == 201
        p1_id = c1.json()["id"]
        assert c1.json()["privacy_is_private"] is True

        for untrusted_raw in ({"likes": 7}, {}, {"is_private": False, "privacy": "public", "likes": 11}):
            rec = client.post(
                "/posts/capture",
                json={
                    "url": "https://www.instagram.com/p/DURABLE_PRIV1/",
                    "caption": "SECRET_PRIVATE_CAPTION_DO_NOT_LEAK",
                    "raw_captured": untrusted_raw,
                },
            )
            assert rec.status_code == 201
            assert rec.json()["privacy_is_private"] is True

        # Engagement update did preserve non-privacy field likes=11 inside nested raw_captured
        stored_p1 = app.state.db.get_post(p1_id)
        assert stored_p1["raw_captured"]["raw_captured"]["likes"] == 11
        assert stored_p1["raw_captured"]["raw_captured"]["is_private"] is True

        # Case B: Sensitive media post followed by metadata-only & conflicting recapture
        img_dir = tmp_path / "imgs"
        img_dir.mkdir(parents=True)
        img_file = img_dir / "sens.jpg"
        Image.new("RGB", (24, 24), color=(10, 20, 30)).save(img_file, format="JPEG")
        c2 = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/DURABLE_SENS1/",
                "caption": "Public recipe caption",
                "raw_captured": {"sensitive_media": True},
            },
        )
        assert c2.status_code == 201
        p2_id = c2.json()["id"]
        rec2 = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/DURABLE_SENS1/",
                "caption": "Public recipe caption",
                "raw_captured": {"likes": 42, "sensitive_media": False},
            },
        )
        assert rec2.status_code == 201
        assert rec2.json()["privacy_sensitive_media"] is True

    # Simulate application restart on the exact same SQLite file & analyze with mocked Gemini
    restarted_db = Database(db_path)
    restarted_db.init_schema()
    restarted_settings = settings.model_copy(update={"enable_background_worker": True, "trusted_local_media_roots": [str(img_dir)]})
    gemini = GeminiProvider(api_key="AIzaFakeDurableTestKey", client=httpx.Client(transport=httpx.MockTransport(gemini_handler)))
    router = ProviderRouter(settings=restarted_settings, db=restarted_db, gemini=gemini)

    reloaded_p1 = restarted_db.get_post(p1_id)
    assert reloaded_p1["privacy_is_private"] is True
    assert restarted_db.get_post(p2_id)["privacy_sensitive_media"] is True

    out_p1 = run_post_analysis(restarted_db, restarted_settings, router, p1_id)
    assert outbound_requests == []
    assert out_p1["status"] == "needs_review"
    assert "SECRET_PRIVATE_CAPTION_DO_NOT_LEAK" not in json.dumps(outbound_requests)

    restarted_db.update_post_fields(p2_id, {"media_type": "image", "media_urls": [{"url": str(img_file), "kind": "image", "index": 0}]})
    out_p2 = run_post_analysis(restarted_db, restarted_settings, router, p2_id, ocr_fn=lambda _p: "OCR_SENSITIVE_SHOULD_NOT_SEND")
    assert len(outbound_requests) == 1  # Caption reconcile only, zero vision upload!
    assert "inlineData" not in json.dumps(outbound_requests)
    assert "OCR_SENSITIVE_SHOULD_NOT_SEND" not in json.dumps(outbound_requests)
    assert "OCR_SENSITIVE_SHOULD_NOT_SEND" in (out_p2.get("ocr_text") or "")


def test_explicit_authenticated_privacy_relaxation_preserves_data_and_requires_confirmation(tmp_path: Path):
    settings = Settings(
        db_path=str(tmp_path / "relax.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        api_token="tok-relax",
        llm_provider="mock",
        enable_background_worker=False,
        embedding_backend="hash",
    )
    app = create_app(settings)
    with TestClient(app, headers={"Authorization": "Bearer tok-relax", "Host": "127.0.0.1:8765"}) as client:
        c = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/RELAX1/",
                "caption": "Cooking experiment",
                "hashtags": ["private"],
                "raw_captured": {"is_private": True, "sensitive_media": True, "likes": 5},
            },
        )
        post_id = c.json()["id"]
        client.patch(f"/posts/{post_id}", json={"user_note": "Keep this personal note", "final_collection": "Recipes"})

        # Without explicit confirmation, relaxing privacy MUST be rejected with HTTP 400
        deny1 = client.patch(f"/posts/{post_id}", json={"is_private": False})
        assert deny1.status_code == 400
        deny2 = client.post(f"/posts/{post_id}/privacy", json={"sensitive_media": False, "confirm_privacy_relaxation": False})
        assert deny2.status_code == 400
        assert app.state.db.get_post(post_id)["privacy_is_private"] is True

        # With explicit confirmation, relaxation succeeds and preserves annotations + non-privacy raw metadata
        ok = client.post(
            f"/posts/{post_id}/privacy",
            json={"is_private": False, "sensitive_media": False, "confirm_privacy_relaxation": True},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["privacy_is_private"] is False
        assert body["privacy_sensitive_media"] is False
        assert body["privacy_revision"] == 2
        assert body["user_note"] == "Keep this personal note"
        assert body["final_collection"] == "Recipes"
        assert "private" not in [h.lower() for h in body["hashtags"]]
        assert app.state.db.get_post(post_id)["raw_captured"]["raw_captured"]["likes"] == 5

        # Subsequent engagement-only recapture does NOT flip privacy back on
        rec = client.post(
            "/posts/capture",
            json={"url": "https://www.instagram.com/p/RELAX1/", "raw_captured": {"likes": 8}},
        )
        assert rec.json()["privacy_is_private"] is False
        assert rec.json()["privacy_revision"] == 2


# ---------------------------------------------------------------------------
# 2. Concurrent mid-run privacy revocation across every stage & in-flight
# ---------------------------------------------------------------------------


def test_concurrent_privacy_revocation_before_vision_reconcile_search_and_similar_post(tmp_path: Path, monkeypatch):
    db = Database(tmp_path / "conc_rev.db")
    db.init_schema()

    img_dir = tmp_path / "cimgs"
    img_dir.mkdir(parents=True)
    img_file = img_dir / "img.jpg"
    Image.new("RGB", (24, 24), color=(80, 90, 100)).save(img_file, format="JPEG")

    gemini_calls: list[dict] = []
    ddgs_calls: list[str] = []

    def gemini_ok(req: httpx.Request) -> httpx.Response:
        gemini_calls.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": json.dumps({"about": "a", "content_type": "news", "summary": "s", "tags": [], "claims": ["Mars has two small moons named Phobos and Deimos."], "why_saved": "w", "suggested_collection": None, "confidence": 0.9, "signals_mismatch": False})}]}}],
                "usageMetadata": {"totalTokenCount": 30},
            },
        )

    _install_ddgs_handler(monkeypatch, lambda q, _m: ddgs_calls.append(q) or [])
    settings = Settings(
        db_path=str(tmp_path / "conc_rev.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        trusted_local_media_roots=[str(img_dir)],
        llm_provider="gemini",
        gemini_api_key="AIzaConcurrentTestKey",
        embedding_backend="hash",
    )
    router = ProviderRouter(
        settings=settings,
        db=db,
        gemini=GeminiProvider(api_key="AIzaConcurrentTestKey", client=httpx.Client(transport=httpx.MockTransport(gemini_ok))),
    )

    # Scenario A: Post becomes sensitive_media=True right before vision dispatch (via ocr_fn sync barrier)
    p_vis, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/REV_VIS/",
            caption="OCR_HOOK_PRIVATE_TEST",
            media_type="image",
            media_urls=[{"url": str(img_file), "kind": "image", "index": 0}],
        )
    )
    db.update_post_fields(p_vis["id"], {"user_note": "Keep local annotation"})

    def ocr_escalates_privacy(_path: Path) -> str:
        ev = threading.Event()
        def _bg():
            db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/REV_VIS/", raw_captured={"sensitive_media": True}))
            ev.set()
        t = threading.Thread(target=_bg)
        t.start()
        assert ev.wait(timeout=5)
        t.join(timeout=5)
        return "LOCAL_OCR_PRESERVED"

    res_vis = run_post_analysis(db, settings, router, p_vis["id"], ocr_fn=ocr_escalates_privacy)
    assert gemini_calls == []  # zero vision & zero reconcile calls!
    assert res_vis["status"] == "needs_review"
    assert res_vis["user_note"] == "Keep local annotation"
    vis_cps = db.get_stage_checkpoints(p_vis["id"])
    assert vis_cps["ocr"]["output"]["combined_text"] == "LOCAL_OCR_PRESERVED"

    # Scenario B: Public post recaptured as is_private=True during similar_posts right before reconciliation
    p_rec, _ = db.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/REV_REC/", caption="PRIVATE_MID_RUN_CAPTION")
    )
    def sim_revokes_target(_post: dict) -> list[dict]:
        db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/REV_REC/", raw_captured={"is_private": True}))
        return []

    res_rec = run_post_analysis(db, settings, router, p_rec["id"], similar_posts_fn=sim_revokes_target)
    assert gemini_calls == []
    assert res_rec["status"] == "needs_review"
    assert "cloud_privacy_restricted" in res_rec["unavailable_layers"]
    assert res_rec["privacy_revision"] == 2

    # Scenario C1: Referenced similar_post becomes is_private=True before reconcile builds prompt -> omitted safely
    sp_pub, _ = db.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/SIM_BECOMES_PRIV/", caption="Similar summary source")
    )
    db.update_post_fields(sp_pub["id"], {"status": "analyzed", "ai_summary": "SIMILAR_BECAME_PRIVATE_SENTINEL"})
    sp_loaded = db.get_post(sp_pub["id"])

    p_ref, _ = db.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/TARGET_REF/", caption="Public topic needing similar post")
    )
    def sim_escalates_other(_post: dict) -> list[dict]:
        db.update_post_privacy(sp_pub["id"], is_private=True)
        return [sp_loaded]  # return stale in-memory copy!

    res_ref = run_post_analysis(db, settings, router, p_ref["id"], similar_posts_fn=sim_escalates_other)
    assert "SIMILAR_BECAME_PRIVATE_SENTINEL" not in json.dumps(gemini_calls)
    assert len(gemini_calls) == 1
    assert res_ref["status"] == "analyzed"

    # Scenario C2: Included similar_post becomes is_private=True right before Gemini HTTP send
    # -> attempt 0 aborts cleanly with zero leaked sentinel, purges tainted checkpoints, and recomputes cleanly without it
    gemini_calls.clear()
    sp_late, _ = db.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/SIM_LATE_REV/", caption="Late similar source")
    )
    db.update_post_fields(sp_late["id"], {"status": "analyzed", "ai_summary": "LATE_SIMILAR_PRIVATE_SENTINEL"})
    sp_late_loaded = db.get_post(sp_late["id"])
    p_ref2, _ = db.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/TARGET_REF_2/", caption="Public topic with late similar revocation")
    )
    orig_generate = router.generate
    def intercept_generate(*args, **kwargs):
        if kwargs.get("operation") == "reconciliation":
            db.update_post_privacy(sp_late["id"], is_private=True)
        return orig_generate(*args, **kwargs)
    monkeypatch.setattr(router, "generate", intercept_generate)

    res_ref2 = run_post_analysis(
        db,
        settings,
        router,
        p_ref2["id"],
        similar_posts_fn=lambda _post: [sp_late_loaded],
    )
    assert "LATE_SIMILAR_PRIVATE_SENTINEL" not in json.dumps(gemini_calls)
    assert len(gemini_calls) == 1
    assert res_ref2["status"] == "analyzed"
    assert db.get_stage_checkpoints(p_ref2["id"])["reconcile"]["output"]["similar_post_dependencies"] == []


def test_concurrent_privacy_revocation_between_factcheck_claims_and_during_inflight_http(tmp_path: Path, monkeypatch):
    db = Database(tmp_path / "conc_fc_inflight.db")
    db.init_schema()

    ddgs_queries: list[str] = []
    http_calls = 0
    in_flight_entered = threading.Event()
    allow_http_return = threading.Event()
    use_inflight_barrier = {"flag": False}

    def gemini_handler(req: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        body_text = req.content.decode("utf-8")
        if use_inflight_barrier["flag"]:
            in_flight_entered.set()
            assert allow_http_return.wait(timeout=5)
        if "Evaluate claim" in body_text:
            payload = {"verdict": "supported", "explanation": "ok"}
        else:
            payload = {
                "about": "Multi-claim science post",
                "content_type": "news",
                "summary": "STALE_INFLIGHT_SUMMARY_MUST_NOT_PUBLISH",
                "tags": ["science"],
                "claims": [
                    "claim_one: Earth orbits the Sun every 365 days.",
                    "claim_two: Mars orbits the Sun every 687 days.",
                ],
                "why_saved": "Science",
                "suggested_collection": None,
                "confidence": 0.92,
                "signals_mismatch": False,
            }
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}], "usageMetadata": {"totalTokenCount": 40}},
        )

    settings = Settings(
        db_path=str(tmp_path / "conc_fc_inflight.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="gemini",
        gemini_api_key="AIzaConcurrentMultiClaim",
        embedding_backend="hash",
    )
    router = ProviderRouter(
        settings=settings,
        db=db,
        gemini=GeminiProvider(api_key="AIzaConcurrentMultiClaim", client=httpx.Client(transport=httpx.MockTransport(gemini_handler))),
    )

    # 1. Privacy revocation BETWEEN Claim 1 search and Claim 2 search
    p_fc, _ = db.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/FC_MID_REV/", caption="Science facts", media_type="text")
    )

    def ddgs_revokes_after_claim1(q: str, _m: int):
        ddgs_queries.append(q)
        if len(ddgs_queries) == 1:
            # Mutate post to private before Claim 2 runs!
            db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/FC_MID_REV/", raw_captured={"is_private": True}))
        return [{"title": "Science Ref", "href": "https://example.edu/science", "body": "Verified."}]

    _install_ddgs_handler(monkeypatch, ddgs_revokes_after_claim1)
    out_fc = run_post_analysis(db, settings, router, p_fc["id"])
    # Claim 1 searched once, then Claim 1 factcheck LLM evaluation hit PrivacyRevokedMidRunError BEFORE Claim 2 searched!
    assert len(ddgs_queries) == 1
    assert out_fc["status"] == "needs_review"
    assert out_fc["fact_check_status"] != "checked"
    assert "factcheck" not in db.get_stage_checkpoints(p_fc["id"])
    assert "reconcile" not in db.get_stage_checkpoints(p_fc["id"])

    # 2. Privacy restriction WHILE Gemini HTTP call is already in flight
    p_inf, _ = db.upsert_captured_post(
        PostCaptureRequest(url="https://www.instagram.com/p/INFLIGHT_REV/", caption="In-flight target", media_type="text")
    )
    db.update_post_fields(
        p_inf["id"],
        {
            "status": "analyzed",
            "ai_summary": "PRIOR_VALID_ANALYSIS_KEEP_SAFE",
            "analyzed_at": "2026-01-01T00:00:00Z",
            "user_note": "In-flight local note",
        },
    )
    db.begin_reanalysis_snapshot(p_inf["id"])

    use_inflight_barrier["flag"] = True
    result_holder: dict = {}

    def worker_fn():
        result_holder["out"] = run_post_analysis(db, settings, router, p_inf["id"])

    t = threading.Thread(target=worker_fn)
    t.start()
    assert in_flight_entered.wait(timeout=5)
    # While Gemini HTTP is blocked mid-flight, mark the post private!
    db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/INFLIGHT_REV/", raw_captured={"is_private": True}))
    allow_http_return.set()
    t.join(timeout=5)

    final_inf = db.get_post(p_inf["id"])
    assert final_inf["status"] == "needs_review"
    assert "STALE_INFLIGHT_SUMMARY_MUST_NOT_PUBLISH" not in (final_inf.get("ai_summary") or "")
    assert final_inf["user_note"] == "In-flight local note"
    assert final_inf["previous_analysis"]["ai_summary"] == "PRIOR_VALID_ANALYSIS_KEEP_SAFE"
    assert "reconcile" not in db.get_stage_checkpoints(p_inf["id"])

    # 3. Direct stale publish rejection check using expected_privacy_revision
    p_pub, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/PUB_STALE/", caption="Test"))
    old_rev = db.get_post(p_pub["id"])["privacy_revision"]
    db.update_post_privacy(p_pub["id"], is_private=True)
    pub_res, _ = db.publish_analysis_atomically(
        p_pub["id"],
        {"status": "analyzed", "ai_summary": "STALE_SHOULD_FAIL"},
        expected_privacy_revision=old_rev,
    )
    assert pub_res["status"] != "analyzed"
    assert pub_res["ai_summary"] is None
    assert pub_res["analysis_stale"] is True


def test_migration_v5_idempotency_and_legacy_privacy_backfill(tmp_path: Path):
    legacy_db_path = tmp_path / "legacy_v4.db"
    # Build a legacy v4 database BEFORE Migration v5 privacy columns existed
    seed_db = Database(legacy_db_path)
    seed_db.init_schema()
    with seed_db.connect() as conn:
        conn.execute(
            """
            INSERT INTO posts (id, url, caption, hashtags_json, raw_captured_json, status, ai_summary, analyzed_at, created_at, updated_at)
            VALUES ('leg-priv', 'https://instagram.com/p/LEG1/', 'Legacy private', '[]', ?, 'analyzed', 'old sum', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
            """,
            (json.dumps({"raw_captured": {"is_private": True, "likes": 3}}),),
        )
        conn.execute(
            """
            INSERT INTO posts (id, url, caption, hashtags_json, raw_captured_json, status, created_at, updated_at)
            VALUES ('leg-sens', 'https://instagram.com/p/LEG2/', 'Legacy sensitive', '["sensitive"]', '{}', 'pending_analysis', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
            """,
        )
        # Simulate pre-v5 schema_migrations state by clearing migration 5 and resetting flags to inspect backfill
        conn.execute("DELETE FROM schema_migrations WHERE version = 5")
        conn.execute("UPDATE posts SET privacy_is_private = 0, privacy_sensitive_media = 0, privacy_source = 'default', analysis_privacy_revision = 0")

    # Running init_schema twice is idempotent and accurately backfills durable columns without destroying raw_captured_json
    migrated = Database(legacy_db_path)
    migrated.init_schema()
    migrated.init_schema()

    p_leg1 = migrated.get_post("leg-priv")
    p_leg2 = migrated.get_post("leg-sens")
    assert p_leg1["privacy_is_private"] is True
    assert p_leg1["raw_captured"]["raw_captured"]["likes"] == 3
    assert p_leg1["analysis_privacy_revision"] == 1
    assert p_leg2["privacy_sensitive_media"] is True

    with sqlite3.connect(legacy_db_path) as raw_conn:
        assert raw_conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert raw_conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0] == 2
