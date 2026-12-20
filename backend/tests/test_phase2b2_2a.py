from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from app.config import Settings
from app.db import Database
from app.main import create_app
from app.models import PostCaptureRequest
from app.privacy import PrivacyRevokedMidRunError
from app.providers.base import ProviderUnavailableError, RateLimitError
from app.providers.gemini import GeminiProvider
from app.providers.model_catalog import DEFAULT_GEMINI_QUOTA_POOL_ID, ModelCatalogEntry
from app.providers.model_selector import ModelSelector
from app.providers.quota_ledger import (
    RESERVATION_STATE_CANCELLED,
    RESERVATION_STATE_RESERVED,
    RESERVATION_STATE_SETTLED,
    TransactionalQuotaLedger,
)
from app.providers.router import ProviderRouter
from app.queue import process_one_job


def _seed_verified_model(
    db: Database,
    model_id: str,
    *,
    quota_pool_id: str = DEFAULT_GEMINI_QUOTA_POOL_ID,
    rpm_limit: int = 10,
    tpm_limit: int = 50_000,
    rpd_limit: int = 100,
    priority_tier: int = 10,
) -> None:
    db.upsert_model_catalog_entry(
        ModelCatalogEntry(
            model_id=model_id,
            display_name=model_id,
            provider="gemini",
            supports_text=True,
            supports_vision=True,
            supports_structured_json=True,
            context_token_limit=1_048_576,
            output_token_limit=65_536,
            free_tier_eligible=True,
            verified=True,
            quota_pool_id=quota_pool_id,
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
            rpd_limit=rpd_limit,
            priority_tier=priority_tier,
            config_source="user_verified",
            verified_at="2026-12-20T00:00:00+00:00",
        ).to_db_dict()
    )


def test_final_dispatch_authorization_after_local_prep_and_unsent_release(tmp_path: Path):
    db_file = tmp_path / "unsent_prep.db"
    db = Database(db_file)
    db.init_schema()
    _seed_verified_model(db, "gemini-2.5-flash", rpm_limit=1, rpd_limit=10)
    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/PRE_SEND/", caption="Public"))

    http_calls: list[str] = []

    def _transport(req: httpx.Request) -> httpx.Response:
        http_calls.append(str(req.url))
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
            },
        )

    settings = Settings(
        db_path=str(db_file),
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
    )
    gp = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(_transport)),
    )

    # Case A: Post becomes private during local `_build_parts` prep BEFORE `_final_dispatch_gate` executes!
    orig_build_parts = gp._build_parts

    def _flip_private_during_prep(prompt: str, image_paths: list[Path] | None) -> list[dict[str, Any]]:
        parts = orig_build_parts(prompt, image_paths)
        db.update_post_privacy(post["id"], is_private=True)
        return parts

    gp._build_parts = _flip_private_during_prep  # type: ignore[method-assign]
    router = ProviderRouter(settings, db, gemini=gp)
    with pytest.raises(PrivacyRevokedMidRunError):
        router.generate("check privacy before send", post_id=post["id"], operation="reconciliation")

    assert len(http_calls) == 0
    with db.connect() as conn:
        res_rows = conn.execute("SELECT state, counted_against_quota FROM quota_reservations").fetchall()
        assert len(res_rows) == 1
        assert res_rows[0]["state"] == RESERVATION_STATE_CANCELLED
        assert int(res_rows[0]["counted_against_quota"]) == 0
        # Zero provider failures/cooldowns recorded for known-unsent request
        assert conn.execute("SELECT COUNT(*) FROM quota_cooldowns").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM provider_call_events WHERE outcome = 'failed'").fetchone()[0] == 0

    # Case B: Local prep raises an exception before dispatch gate -> reservation cancelled cleanly, zero quota consumed
    def _boom_prep(prompt: str, image_paths: list[Path] | None) -> list[dict[str, Any]]:
        raise RuntimeError("corrupt local image bytes")

    gp._build_parts = _boom_prep  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="corrupt local image bytes"):
        router.generate("boom before send", operation="reconciliation")
    assert len(http_calls) == 0
    with db.connect() as conn:
        states = [tuple(r) for r in conn.execute("SELECT state, counted_against_quota FROM quota_reservations").fetchall()]
        assert all(s == RESERVATION_STATE_CANCELLED and c == 0 for s, c in states)
        assert conn.execute("SELECT COUNT(*) FROM provider_call_events WHERE outcome = 'failed'").fetchone()[0] == 0


def test_post_response_privacy_change_preserves_settled_usage_and_propagates_typed_error(tmp_path: Path):
    db_file = tmp_path / "post_resp_priv.db"
    db = Database(db_file)
    db.init_schema()
    _seed_verified_model(db, "gemini-2.5-flash", rpm_limit=5, rpd_limit=20)
    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/MID_HTTP/", caption="Public initially"))

    def _transport(req: httpx.Request) -> httpx.Response:
        # Privacy flips mid-HTTP after request was already transmitted
        db.update_post_privacy(post["id"], is_private=True)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"summary":"done"}'}]}}],
                "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 20, "totalTokenCount": 60},
            },
        )

    settings = Settings(
        db_path=str(db_file),
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
    )
    gp = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(_transport)),
    )
    router = ProviderRouter(settings, db, gemini=gp)

    with pytest.raises(PrivacyRevokedMidRunError):
        router.generate("mid http privacy", post_id=post["id"], operation="reconciliation", expect_json=True)

    with db.connect() as conn:
        # Reservation stays settled with exact actual usage, NOT failed / cannot_fail_settled!
        r_row = conn.execute("SELECT state, actual_total_tokens, counted_against_quota FROM quota_reservations").fetchone()
        assert r_row["state"] == RESERVATION_STATE_SETTLED
        assert int(r_row["actual_total_tokens"]) == 60
        assert int(r_row["counted_against_quota"]) == 1
        # Exactly one usage_ledger row and one success event recorded
        ul = conn.execute("SELECT COUNT(*), COALESCE(SUM(tokens_used), 0) FROM usage_ledger").fetchone()
        assert tuple(ul) == (1, 60)
        pe = conn.execute("SELECT COUNT(*) FROM provider_call_events WHERE outcome = 'success'").fetchone()[0]
        assert pe == 1
        # Zero provider cooldowns or suspensions created
        assert conn.execute("SELECT COUNT(*) FROM quota_cooldowns").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM provider_suspensions").fetchone()[0] == 0


def test_missing_and_incomplete_usage_metadata_uses_conservative_estimates(tmp_path: Path):
    db_file = tmp_path / "usage_meta.db"
    db = Database(db_file)
    db.init_schema()
    _seed_verified_model(db, "gemini-2.5-flash", rpm_limit=10, rpd_limit=50)

    responses = iter(
        [
            {"candidates": [{"content": {"parts": [{"text": "hello world response"}]}}]},
            {
                "candidates": [{"content": {"parts": [{"text": "partial metadata reply"}]}}],
                "usageMetadata": {"promptTokenCount": 55},
            },
            {
                "candidates": [{"content": {"parts": [{"text": "exact"}]}}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 8, "totalTokenCount": 20},
            },
        ]
    )

    def _transport(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(responses))

    gp = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(_transport)),
    )
    settings = Settings(
        db_path=str(db_file),
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
    )
    router = ProviderRouter(settings, db, gemini=gp)

    # Case A: Missing usageMetadata -> conservative estimate > 0, flagged estimated
    r1 = router.generate("a long prompt with meaningful content", operation="reconciliation")
    assert r1.usage_is_estimated is True
    assert r1.tokens_used > 0

    # Case B: Partial usageMetadata -> conservative estimate > 55, flagged estimated
    r2 = router.generate("another prompt", operation="reconciliation")
    assert r2.usage_is_estimated is True
    assert r2.tokens_used > 55

    # Case C: Complete usageMetadata -> exact total, not estimated
    r3 = router.generate("exact prompt", operation="reconciliation")
    assert r3.usage_is_estimated is False
    assert r3.tokens_used == 20

    with db.connect() as conn:
        tot_ledger = conn.execute("SELECT COALESCE(SUM(tokens_used), 0) FROM usage_ledger").fetchone()[0]
        assert tot_ledger == r1.tokens_used + r2.tokens_used + r3.tokens_used


def test_no_eligible_models_prevents_repeated_claims_and_preserves_jobs(tmp_path: Path):
    db_file = tmp_path / "no_models.db"
    db = Database(db_file)
    db.init_schema()
    # Built-in models remain unverified & ineligible by default
    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/NO_MODELS/", caption="Waiting"))
    db.enqueue_job(post["id"])
    db.upsert_stage_checkpoint(
        post_id=post["id"],
        stage_key="ocr",
        input_fingerprint="fp-nm",
        config_fingerprint="cfg-nm",
        algorithm_version="1",
        status="completed",
        output={"ocr_text": "keep me"},
    )
    settings = Settings(
        db_path=str(db_file),
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
        enable_background_worker=True,
    )
    router = ProviderRouter(settings, db)
    assert process_one_job(db, settings, router) is False
    job = db.get_post_jobs(post["id"])[0]
    assert job["status"] == "queued"
    assert job["attempts"] == 0
    assert db.get_stage_checkpoints(post["id"])["ocr"]["output"]["ocr_text"] == "keep me"

    with pytest.raises(ProviderUnavailableError) as exc_nm:
        router.generate("direct call", operation="reconciliation")
    assert exc_nm.value.error_category == "no_eligible_model"
    assert exc_nm.value.requires_manual_action is True


def test_quota_scope_model_isolated_fallback_vs_shared_and_project_stop(tmp_path: Path):
    # Part 1: Real GeminiProvider 429 PerModel -> model_isolated cooldown -> fallback to second independent model!
    db_file = tmp_path / "scope_iso.db"
    db = Database(db_file)
    db.init_schema()
    db.upsert_quota_pool("gemini:pool_lite", rpm_limit=10, rpd_limit=50)
    db.upsert_quota_pool("gemini:pool_flash", rpm_limit=10, rpd_limit=50)
    _seed_verified_model(db, "gemini-2.5-flash-lite", quota_pool_id="gemini:pool_lite", priority_tier=10)
    _seed_verified_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_flash", priority_tier=20)

    calls: list[str] = []

    def _iso_transport(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        calls.append(url)
        if "gemini-2.5-flash-lite" in url:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "Per-model RPM limit reached",
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [{"quotaId": "GenerateRequestsPerMinutePerModel"}],
                            },
                            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "45s"},
                        ],
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "fallback ok"}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
            },
        )

    settings = Settings(
        db_path=str(db_file),
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
    )
    gp = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(_iso_transport)),
    )
    router = ProviderRouter(settings, db, gemini=gp)
    resp = router.generate("test model_isolated fallback", operation="reconciliation")
    assert resp.model == "gemini-2.5-flash"
    assert len(calls) == 2

    cds = TransactionalQuotaLedger(db, settings).list_active_cooldowns(read_only=True)
    assert len(cds) == 1
    assert cds[0]["scope"] == "model"
    assert cds[0]["target_key"] == "gemini-2.5-flash-lite"

    # Part 2: PerProject / shared / unknown 429 -> provider cooldown -> STOPS immediately without cycling!
    for idx, quota_id in enumerate(
        (
            "GenerateRequestsPerMinutePerProject",
            "GenerateRequestsPerMinutePerPoolShared",
            "UnknownQuotaMetric",
        )
    ):
        db_p_file = tmp_path / f"scope_stop_{idx}.db"
        db_p = Database(db_p_file)
        db_p.init_schema()
        _seed_verified_model(db_p, "gemini-2.5-flash-lite", quota_pool_id="gemini:pool_lite", priority_tier=10)
        _seed_verified_model(db_p, "gemini-2.5-flash", quota_pool_id="gemini:pool_flash", priority_tier=20)
        p_calls: list[str] = []

        def _stop_transport(req: httpx.Request, qid: str = quota_id, cl: list[str] = p_calls) -> httpx.Response:
            cl.append(str(req.url))
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "Quota exceeded",
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [{"quotaId": qid}],
                            }
                        ],
                    }
                },
            )

        s_p = Settings(
            db_path=str(db_p_file),
            gemini_api_key="test-key",
            llm_provider="gemini",
            gemini_adaptive_routing_enabled=True,
        )
        gp_p = GeminiProvider(
            api_key="test-key",
            model="gemini-2.5-flash",
            client=httpx.Client(transport=httpx.MockTransport(_stop_transport)),
        )
        with pytest.raises(RateLimitError):
            ProviderRouter(s_p, db_p, gemini=gp_p).generate("stop here", operation="reconciliation")
        assert len(p_calls) == 1
        p_cds = TransactionalQuotaLedger(db_p, s_p).list_active_cooldowns(read_only=True)
        assert len(p_cds) == 1
        assert p_cds[0]["scope"] == "provider"


def test_dashboard_catalog_and_summary_snapshots_are_strictly_read_only(tmp_path: Path):
    db_file = tmp_path / "readonly_dash.db"
    db = Database(db_file)
    db.init_schema()
    _seed_verified_model(db, "gemini-2.5-flash", rpm_limit=5, rpd_limit=20)

    settings = Settings(
        db_path=str(db_file),
        api_token="ro-token-12345",
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=False,
    )
    ledger = TransactionalQuotaLedger(db, settings)
    past_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    exp_iso = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()

    # Seed expired undispatched reservation, expired cooldown, and expired suspension
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO quota_reservations (
                reservation_id, provider, model_id, quota_pool_id,
                project_scope, operation, state, requests_reserved,
                estimated_input_tokens, quota_day_key, month_key, counted_against_quota,
                reserved_at, expires_at, updated_at
            ) VALUES (
                'exp-res-ro', 'gemini', 'gemini-2.5-flash', 'gemini:default_project_pool',
                'default', 'reconciliation', 'reserved', 1,
                50, '2026-12-20', '2026-12', 1,
                ?, ?, ?
            )
            """,
            (past_iso, exp_iso, past_iso),
        )
        conn.execute(
            """
            INSERT INTO quota_cooldowns (
                scope, target_key, provider, error_category, reason,
                cooldown_until, requires_manual_action, quota_scope_unknown,
                created_at, updated_at
            ) VALUES ('model', 'gemini-2.5-flash', 'gemini', 'rate_limit', 'expired cd', ?, 0, 0, ?, ?)
            """,
            (exp_iso, past_iso, past_iso),
        )
        conn.execute(
            """
            INSERT INTO provider_suspensions (
                provider, scope, model, error_category, reason,
                suspended_until, requires_manual_action, suspended_at, updated_at
            ) VALUES ('gemini', 'model', 'gemini-2.5-flash', 'rate_limit', 'expired susp', ?, 0, ?, ?)
            """,
            (exp_iso, past_iso, past_iso),
        )

    # Read-only snapshot + dashboard GET endpoints MUST NOT delete or modify any row!
    snap = ModelSelector(db, settings, ledger).build_catalog_status_snapshot()
    assert snap["active_cooldowns"] == []

    app = create_app(settings)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {settings.api_token}"}
    assert client.get("/dashboard/api/catalog", headers=headers).status_code == 200
    assert client.get("/dashboard/api/summary", headers=headers).status_code == 200

    with db.connect() as conn:
        assert conn.execute("SELECT state FROM quota_reservations WHERE reservation_id = 'exp-res-ro'").fetchone()[0] == RESERVATION_STATE_RESERVED
        assert conn.execute("SELECT COUNT(*) FROM quota_cooldowns").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM provider_suspensions").fetchone()[0] == 1

    # Explicit maintenance path DOES clean up expired reservation & cooldown
    ledger.recover_orphaned_reservations()
    ledger.list_active_cooldowns(read_only=False)
    with db.connect() as conn:
        assert conn.execute("SELECT state FROM quota_reservations WHERE reservation_id = 'exp-res-ro'").fetchone()[0] == RESERVATION_STATE_CANCELLED
        assert conn.execute("SELECT COUNT(*) FROM quota_cooldowns").fetchone()[0] == 0
