"""Phase 2B.1.3 regression tests: strict capture completeness semantics and material recapture invalidation."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as wait_futures
from pathlib import Path
import threading
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.db import Database, normalize_media_identity_url
from app.providers.mock import MockProvider
from app.providers.router import ProviderRouter
from app.queue import QueueWorker, process_one_job


def _auth_client(app, token: str = "tok-2b13") -> TestClient:
    return TestClient(app, headers={"Authorization": f"Bearer {token}", "Host": "127.0.0.1:8765"})


def _img(name: str, *, sig: str = "1", idx: int = 0) -> dict:
    return {
        "url": f"https://scontent.cdninstagram.com/v/{name}.jpg?oe={sig}&oh=h{sig}",
        "kind": "image",
        "index": idx,
    }


def _identities(post: dict) -> list[str]:
    return [normalize_media_identity_url(m["url"] if isinstance(m, dict) else str(m)) for m in post.get("media_urls", [])]


def test_strict_capture_completeness_semantics_via_api(tmp_path: Path):
    from app.main import create_app

    settings = Settings(
        db_path=str(tmp_path / "strict_complete.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=False,
        api_token="tok-2b13",
    )
    app = create_app(settings)

    with _auth_client(app) as client:
        # Helper to seed fresh post with [A, B]
        def _seed(tag: str) -> str:
            r = client.post(
                "/posts/capture",
                json={
                    "url": f"https://www.instagram.com/p/COMP_{tag}/",
                    "media_type": "carousel",
                    "media_urls": [_img("A", idx=0), _img("B", idx=1)],
                    "caption": "Original full detailed sourdough guide with exact schedule.",
                    "top_comments": [
                        {"author": "u1", "text": "Comment one", "likes": 1},
                        {"author": "u2", "text": "Comment two", "likes": 2},
                    ],
                    "source": "detail",
                },
            )
            assert r.status_code == 201
            return r.json()["id"]

        # 1. Explicit capture_complete=False with empty raw_captured -> preserves [A, B, C, D]
        _seed("FALSE_EMPTY")
        r1 = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/COMP_FALSE_EMPTY/",
                "media_type": "carousel",
                "media_urls": [_img("B", sig="2", idx=0), _img("C", idx=1), _img("D", idx=2)],
                "capture_complete": False,
                "raw_captured": {},
                "source": "detail",
            },
        )
        assert r1.status_code == 201
        assert _identities(r1.json()) == [
            "https://scontent.cdninstagram.com/v/A.jpg",
            "https://scontent.cdninstagram.com/v/B.jpg",
            "https://scontent.cdninstagram.com/v/C.jpg",
            "https://scontent.cdninstagram.com/v/D.jpg",
        ]

        # 2. Codex repro: capture_complete=False with raw_captured={"capture_complete": "false"} -> MUST preserve [A, B, C, D]
        _seed("FALSE_STRFALSE")
        r2 = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/COMP_FALSE_STRFALSE/",
                "media_type": "carousel",
                "media_urls": [_img("B", idx=0), _img("C", idx=1), _img("D", idx=2)],
                "capture_complete": False,
                "raw_captured": {"capture_complete": "false"},
                "source": "detail",
            },
        )
        assert r2.status_code == 201
        assert len(r2.json()["media_urls"]) == 4
        assert "https://scontent.cdninstagram.com/v/A.jpg" in _identities(r2.json())

        # 3. Codex repro: capture_complete=False with raw_captured={"media_complete": True} -> top-level False MUST win!
        _seed("FALSE_RAWTRUE")
        r3 = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/COMP_FALSE_RAWTRUE/",
                "media_type": "carousel",
                "media_urls": [_img("B", idx=0), _img("C", idx=1), _img("D", idx=2)],
                "capture_complete": False,
                "raw_captured": {"media_complete": True},
                "source": "detail",
            },
        )
        assert r3.status_code == 201
        assert len(r3.json()["media_urls"]) == 4
        assert "https://scontent.cdninstagram.com/v/A.jpg" in _identities(r3.json())

        # 4. Null / Missing completeness -> unknown, NEVER authorizes replacement
        for tag, extra in [("NULL", {"capture_complete": None}), ("MISSING", {})]:
            _seed(tag)
            r = client.post(
                "/posts/capture",
                json={
                    "url": f"https://www.instagram.com/p/COMP_{tag}/",
                    "media_type": "carousel",
                    "media_urls": [_img("B", idx=0), _img("C", idx=1), _img("D", idx=2)],
                    "source": "detail",
                    **extra,
                },
            )
            assert r.status_code == 201
            assert len(r.json()["media_urls"]) == 4

        # 5. String booleans: "false" preserves, "true" replaces, arbitrary/invalid strings ("yes", "1", "invalid", 123) NEVER mean true
        for idx_bad, (top_val, raw_val) in enumerate(
            [
                ("false", {}),
                ("invalid", {}),
                ("yes", {}),
                ("1", {}),
                (123, {}),
                (None, {"capture_complete": "not_a_boolean"}),
                (None, {"media_complete": "yes"}),
                (None, {"media_complete": 1}),
            ]
        ):
            tag = f"INVALID_{idx_bad}"
            _seed(tag)
            r = client.post(
                "/posts/capture",
                json={
                    "url": f"https://www.instagram.com/p/COMP_{tag}/",
                    "media_type": "carousel",
                    "media_urls": [_img("B", idx=0), _img("C", idx=1), _img("D", idx=2)],
                    "capture_complete": top_val,
                    "raw_captured": raw_val,
                    "source": "detail",
                },
            )
            assert r.status_code == 201
            assert len(r.json()["media_urls"]) == 4, f"Unexpected replacement for top={top_val}, raw={raw_val}"

        # 6. Conflicting signals (whole=True + media_complete=False, or raw capture_complete="true" + media_complete="false")
        _seed("CONFLICT_1")
        r_conf = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/COMP_CONFLICT_1/",
                "media_type": "carousel",
                "media_urls": [_img("B", idx=0), _img("C", idx=1), _img("D", idx=2)],
                "capture_complete": True,
                "media_complete": False,
                "caption": "Updated full caption accepted because caption completeness wasn't false",
                "source": "detail",
            },
        )
        assert r_conf.status_code == 201
        assert len(r_conf.json()["media_urls"]) == 4  # media preserved due to media_complete=False!

        _seed("CONFLICT_2")
        r_conf2 = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/COMP_CONFLICT_2/",
                "media_type": "carousel",
                "media_urls": [_img("B", idx=0), _img("C", idx=1), _img("D", idx=2)],
                "raw_captured": {"capture_complete": "true", "media_complete": "false"},
                "source": "detail",
            },
        )
        assert r_conf2.status_code == 201
        assert len(r_conf2.json()["media_urls"]) == 4

        # 7. Aspect separation + valid True / "true": replaces media [A,B] with [B,C,D] while preserving full caption if caption_complete=False!
        _seed("TRUE_ASPECT")
        r_true = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/COMP_TRUE_ASPECT/",
                "media_type": "carousel",
                "media_urls": [_img("B", idx=0), _img("C", idx=1), _img("D", idx=2)],
                "media_complete": "true",
                "caption_complete": False,
                "caption": "Short snippet",
                "source": "detail",
            },
        )
        assert r_true.status_code == 201
        assert _identities(r_true.json()) == [
            "https://scontent.cdninstagram.com/v/B.jpg",
            "https://scontent.cdninstagram.com/v/C.jpg",
            "https://scontent.cdninstagram.com/v/D.jpg",
        ]
        assert r_true.json()["caption"].startswith("Original full detailed sourdough guide")

        _seed("STR_TRUE")
        r_str_true = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/COMP_STR_TRUE/",
                "media_type": "carousel",
                "media_urls": [_img("B", idx=0), _img("C", idx=1), _img("D", idx=2)],
                "capture_complete": "true",
                "source": "detail",
            },
        )
        assert r_str_true.status_code == 201
        assert _identities(r_str_true.json()) == [
            "https://scontent.cdninstagram.com/v/B.jpg",
            "https://scontent.cdninstagram.com/v/C.jpg",
            "https://scontent.cdninstagram.com/v/D.jpg",
        ]


def test_material_recapture_invalidation_and_incremental_refresh(tmp_path: Path, monkeypatch):
    from app.main import create_app

    monkeypatch.setattr(QueueWorker, "start", lambda self: None)
    img_dir = tmp_path / "img_src"
    img_dir.mkdir(parents=True)
    img_file = img_dir / "slide0.jpg"
    Image.new("RGB", (24, 24), color=(80, 120, 40)).save(img_file, format="JPEG")

    vision_calls = 0
    reconcile_calls = 0

    class CountingMock(MockProvider):
        def generate(self, prompt: str, **kwargs):
            nonlocal vision_calls, reconcile_calls
            if kwargs.get("image_paths"):
                vision_calls += 1
            elif kwargs.get("operation") == "reconcile" or kwargs.get("expect_json"):
                reconcile_calls += 1
            return super().generate(prompt, **kwargs)

    # local_only_mode=True reuses validated cached item_0.jpg offline while MockProvider runs deterministic LLM calls
    settings_enabled = Settings(
        db_path=str(tmp_path / "mat_inval.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        trusted_local_media_roots=[str(img_dir)],
        local_only_mode=True,
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=True,
        queue_poll_interval_seconds=60.0,
        api_token="tok-2b13",
    )
    settings_disabled = settings_enabled.model_copy(update={"enable_background_worker": False})
    app = create_app(settings_enabled)
    db: Database = app.state.db
    router = ProviderRouter(settings=settings_enabled, db=db, mock=CountingMock())

    with _auth_client(app) as client:
        # 1. Initial capture & analysis
        cap1 = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/MAT1/",
                "caption": "Initial sourdough fermentation steps.",
                "author": "baker_one",
                "media_type": "image",
                "media_urls": [{"url": "https://scontent.cdninstagram.com/v/slide0.jpg?oe=1&oh=a", "kind": "image", "index": 0}],
                "top_comments": [{"author": "c1", "text": "Nice crumb!", "likes": 3}],
                "source": "detail",
            },
        )
        assert cap1.status_code == 201
        post_id = cap1.json()["id"]
        # Seed local cached file matching item_0 so offline reuse works without network downloads
        post_cache = Path(settings_enabled.media_cache_dir) / post_id
        post_cache.mkdir(parents=True, exist_ok=True)
        (post_cache / "item_0.jpg").write_bytes(img_file.read_bytes())

        assert process_one_job(db, settings_enabled, router) is True
        analyzed = client.get(f"/posts/{post_id}").json()
        assert analyzed["status"] == "analyzed"
        assert analyzed["analysis_stale"] is False
        assert analyzed["evidence_revision"] == 1
        assert analyzed["analysis_evidence_revision"] == 1
        orig_summary = analyzed["ai_summary"]
        assert vision_calls == 1 and reconcile_calls == 1

        # 2. Non-material recaptures MUST NOT mark stale or schedule new jobs!
        # (a) Identical repeat capture + signed URL refresh + likes count bump + existing_collections change
        r_ident = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/MAT1/",
                "caption": "Initial sourdough fermentation steps.",
                "author": "baker_one",
                "media_type": "image",
                "media_urls": [{"url": "https://scontent.cdninstagram.com/v/slide0.jpg?oe=2&oh=b", "kind": "image", "index": 0}],
                "top_comments": [{"author": "c1", "text": "Nice crumb!", "likes": 15}],
                "existing_collections": ["Baking"],
                "source": "save_click",
                "raw_captured": {"page_url": "https://www.instagram.com/p/MAT1/?taken-by=baker_one"},
            },
        )
        assert r_ident.status_code == 201
        assert r_ident.json()["evidence_changed"] is False
        assert r_ident.json()["analysis_stale"] is False
        assert len(db.get_post_jobs(post_id)) == 1

        # (b) Weaker saved_tab grid recapture that preserves existing evidence
        r_weak = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/MAT1/",
                "caption": "Initial sourdough...",
                "media_type": "image",
                "media_urls": [{"url": "https://scontent.cdninstagram.com/v/grid_other.jpg", "kind": "image", "index": 0}],
                "source": "saved_tab",
            },
        )
        assert r_weak.status_code == 201
        assert r_weak.json()["evidence_changed"] is False
        assert r_weak.json()["analysis_stale"] is False
        assert len(db.get_post_jobs(post_id)) == 1

        # 3. Material caption change -> preserves previous analysis, marks stale, queues 1 reanalyze job
        app.state.settings = settings_disabled
        r_mat = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/MAT1/",
                "caption": "Completely updated sourdough guide: use 82 percent hydration and bake at 250C.",
                "source": "detail",
            },
        )
        assert r_mat.status_code == 201
        mat_body = r_mat.json()
        assert mat_body["evidence_changed"] is True
        assert mat_body["analysis_stale"] is True
        assert mat_body["evidence_revision"] == 2
        assert mat_body["analysis_evidence_revision"] == 1
        assert mat_body["ai_summary"] == orig_summary  # prior analysis preserved!
        assert mat_body["previous_analysis"]["ai_summary"] == orig_summary
        jobs_now = db.get_post_jobs(post_id)
        assert len(jobs_now) == 2
        assert jobs_now[0]["status"] == "queued"
        assert jobs_now[0]["job_type"] == "reanalyze"

        # Repeated material capture while queued coalesces into that same single active job (doesn't add 3rd job)
        r_mat2 = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/MAT1/",
                "caption": "Completely updated sourdough guide: 85 percent hydration.",
                "source": "detail",
            },
        )
        assert r_mat2.status_code == 201
        assert len(db.get_post_jobs(post_id)) == 2
        assert db.get_post_jobs(post_id)[0]["status"] == "queued"

        # Worker-disabled containment: process_one_job refuses to dispatch (0 extra LLM calls)
        router_disabled = ProviderRouter(settings=settings_disabled, db=db, mock=CountingMock())
        assert process_one_job(db, settings_disabled, router_disabled, respect_worker_enabled=True) is False
        assert vision_calls == 1 and reconcile_calls == 1

        # Manual pause containment: also blocks dispatch (0 extra LLM calls)
        app.state.settings = settings_enabled
        db.set_analysis_paused(True, reason="Paused check")
        assert process_one_job(db, settings_enabled, router) is False
        assert vision_calls == 1 and reconcile_calls == 1
        db.set_analysis_paused(False)

        # Provider suspension containment: also blocks dispatch (0 extra LLM calls)
        settings_gemini = settings_enabled.model_copy(update={"llm_provider": "gemini", "local_only_mode": False})
        db.upsert_provider_suspension(
            provider="gemini",
            scope="provider",
            model="",
            error_category="daily_quota_exhausted",
            reason="Simulated quota block",
            requires_manual_action=True,
        )
        assert process_one_job(db, settings_gemini, ProviderRouter(settings=settings_gemini, db=db, mock=CountingMock())) is False
        assert vision_calls == 1 and reconcile_calls == 1
        db.clear_provider_suspension("gemini")

        # 4. Run incremental re-analysis -> reuses valid vision checkpoint (0 new vision calls!) and clears analysis_stale!
        assert process_one_job(db, settings_enabled, router) is True
        refreshed = client.get(f"/posts/{post_id}").json()
        assert refreshed["status"] == "analyzed"
        assert refreshed["analysis_stale"] is False
        assert refreshed["evidence_revision"] == 3
        assert refreshed["analysis_evidence_revision"] == 3
        assert vision_calls == 1  # unchanged cached image checkpoint reused!
        assert reconcile_calls == 2


def test_material_evidence_change_during_active_analysis_prevents_stale_publish_and_retains_followup(
    tmp_path: Path, monkeypatch
):
    from app.main import create_app

    monkeypatch.setattr(QueueWorker, "start", lambda self: None)

    settings = Settings(
        db_path=str(tmp_path / "mid_run_ev.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        enable_background_worker=True,
        queue_poll_interval_seconds=60.0,
        api_token="tok-2b13",
    )
    app = create_app(settings)
    db: Database = app.state.db
    router = ProviderRouter(settings=settings, db=db)

    entered = threading.Event()
    release = threading.Event()
    orig_attr = MockProvider.generate

    def blocking_generate(self, prompt: str, **kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(timeout=5.0)
        return orig_attr(self, prompt, **kwargs)

    with _auth_client(app) as client:
        cap1 = client.post(
            "/posts/capture",
            json={"url": "https://www.instagram.com/p/MIDEV1/", "caption": "Old initial caption v1."},
        )
        assert cap1.status_code == 201
        post_id = cap1.json()["id"]

        monkeypatch.setattr(MockProvider, "generate", blocking_generate)
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(process_one_job, db, settings, router, worker_id="worker-v1")
                assert entered.wait(timeout=5.0)

                # Mid-run material recapture arrives while Worker v1 is analyzing v1
                cap2 = client.post(
                    "/posts/capture",
                    json={"url": "https://www.instagram.com/p/MIDEV1/", "caption": "Materially updated caption v2 with new facts."},
                )
                assert cap2.status_code == 201
                assert cap2.json()["evidence_changed"] is True
                assert cap2.json()["evidence_revision"] == 2

                # Single active job invariant holds strictly even while follow-up is queued on running row
                active_jobs = [j for j in db.get_post_jobs(post_id) if j["status"] in ("queued", "retry_wait", "running")]
                assert len(active_jobs) == 1
                assert active_jobs[0]["status"] == "running"

                # Release Worker v1 to publish and complete job
                release.set()
                assert fut.result(timeout=5.0) is True
        finally:
            release.set()

        # Outdated v1 analysis MUST NOT be marked current! Follow-up reanalyze job MUST be queued!
        monkeypatch.undo()
        after_v1 = client.get(f"/posts/{post_id}").json()
        assert after_v1["analysis_stale"] is True
        assert after_v1["evidence_revision"] == 2
        assert after_v1["analysis_evidence_revision"] == 1
        assert after_v1["status"] != "analyzed"

        jobs_mid = db.get_post_jobs(post_id)
        assert len(jobs_mid) == 2
        assert jobs_mid[0]["status"] == "queued"
        assert jobs_mid[0]["job_type"] == "reanalyze"
        assert jobs_mid[1]["status"] == "completed"

        # Now run follow-up refresh job on v2 -> clears analysis_stale and marks v2 current!
        assert process_one_job(db, settings, ProviderRouter(settings=settings, db=db), worker_id="worker-v2") is True
        final_post = client.get(f"/posts/{post_id}").json()
        assert final_post["status"] == "analyzed"
        assert final_post["analysis_stale"] is False
        assert final_post["evidence_revision"] == 2
        assert final_post["analysis_evidence_revision"] == 2
        assert "Materially updated caption v2" in (final_post.get("extracted_text") or "")
