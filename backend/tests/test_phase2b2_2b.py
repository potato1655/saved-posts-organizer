from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

from app.config import Settings
from app.db import Database
from app.main import create_app
from app.providers.base import RateLimitError
from app.providers.gemini import GeminiProvider
from app.providers.model_catalog import DEFAULT_GEMINI_QUOTA_POOL_ID, ModelCatalogEntry
from app.providers.quota_ledger import (
    RESERVATION_STATE_CANCELLED,
    RESERVATION_STATE_RESERVED,
    TransactionalQuotaLedger,
)
from app.providers.router import ProviderRouter


def _seed_model(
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


def test_mixed_quota_violations_order_independent_and_shared_pool_stop(tmp_path: Path):
    fixed_now = datetime(2026, 12, 20, 17, 0, 0, tzinfo=timezone.utc)

    # All mixed / ambiguous / project-containing violation orders MUST stop after 1 HTTP attempt!
    stop_cases = [
        ("permodel_then_perproject", ["GenerateRequestsPerMinutePerModel", "GenerateRequestsPerMinutePerProject"], "provider"),
        ("perproject_then_permodel", ["GenerateRequestsPerMinutePerProject", "GenerateRequestsPerMinutePerModel"], "provider"),
        ("permodel_then_unknown", ["GenerateRequestsPerMinutePerModel", "CustomAmbiguousMetric"], "provider"),
        ("unknown_then_permodel", ["CustomAmbiguousMetric", "GenerateRequestsPerMinutePerModel"], "provider"),
        ("permodel_then_shared_pool", ["GenerateRequestsPerMinutePerModel", "GenerateRequestsPerMinutePerPoolShared"], "provider"),
    ]
    for label, quota_ids, expected_cd_scope in stop_cases:
        db_file = tmp_path / f"{label}.db"
        db = Database(db_file)
        db.init_schema()
        db.upsert_quota_pool("gemini:pool_a", rpm_limit=10, rpd_limit=50)
        db.upsert_quota_pool("gemini:pool_b", rpm_limit=10, rpd_limit=50)
        _seed_model(db, "gemini-2.5-flash-lite", quota_pool_id="gemini:pool_a", priority_tier=10)
        _seed_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_b", priority_tier=20)

        calls: list[str] = []

        def _transport(req: httpx.Request, qids: list[str] = quota_ids, cl: list[str] = calls) -> httpx.Response:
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
                                "violations": [{"quotaId": q} for q in qids],
                            },
                            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "60s"},
                        ],
                    }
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
        router = ProviderRouter(settings, db, gemini=gp, clock=lambda: fixed_now)
        with pytest.raises(RateLimitError):
            router.generate("test mixed violations", operation="reconciliation")
        assert len(calls) == 1, f"{label} should stop after 1 HTTP attempt, got {len(calls)}"
        cds = TransactionalQuotaLedger(db, settings, clock=lambda: fixed_now).list_active_cooldowns(read_only=True)
        assert len(cds) == 1
        assert cds[0]["scope"] == expected_cd_scope, f"{label} expected cooldown scope {expected_cd_scope}, got {cds[0]['scope']}"

    # PerModel with TWO verified models sharing the SAME quota pool -> MUST stop after 1 HTTP attempt (pool scope)!
    db_shared_file = tmp_path / "shared_pool_permodel.db"
    db_shared = Database(db_shared_file)
    db_shared.init_schema()
    db_shared.upsert_quota_pool("gemini:shared", rpm_limit=10, rpd_limit=50)
    _seed_model(db_shared, "gemini-2.5-flash-lite", quota_pool_id="gemini:shared", priority_tier=10)
    _seed_model(db_shared, "gemini-2.5-flash", quota_pool_id="gemini:shared", priority_tier=20)
    shared_calls: list[str] = []

    def _shared_transport(req: httpx.Request) -> httpx.Response:
        shared_calls.append(str(req.url))
        return httpx.Response(
            429,
            json={
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "PerModel limit",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [{"quotaId": "GenerateRequestsPerMinutePerModel"}],
                        }
                    ],
                }
            },
        )

    s_shared = Settings(
        db_path=str(db_shared_file),
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
    )
    gp_shared = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(_shared_transport)),
    )
    with pytest.raises(RateLimitError):
        ProviderRouter(s_shared, db_shared, gemini=gp_shared, clock=lambda: fixed_now).generate(
            "shared pool permodel", operation="reconciliation"
        )
    assert len(shared_calls) == 1
    shared_cds = TransactionalQuotaLedger(db_shared, s_shared, clock=lambda: fixed_now).list_active_cooldowns(read_only=True)
    assert len(shared_cds) == 1
    assert shared_cds[0]["scope"] == "pool"

    # PerModel with TWO verified models in DISTINCT pools -> falls back cleanly (2 HTTP attempts)!
    db_indep_file = tmp_path / "indep_pool_permodel.db"
    db_indep = Database(db_indep_file)
    db_indep.init_schema()
    db_indep.upsert_quota_pool("gemini:p1", rpm_limit=10, rpd_limit=50)
    db_indep.upsert_quota_pool("gemini:p2", rpm_limit=10, rpd_limit=50)
    _seed_model(db_indep, "gemini-2.5-flash-lite", quota_pool_id="gemini:p1", priority_tier=10)
    _seed_model(db_indep, "gemini-2.5-flash", quota_pool_id="gemini:p2", priority_tier=20)
    indep_calls: list[str] = []

    def _indep_transport(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        indep_calls.append(url)
        if "gemini-2.5-flash-lite" in url:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "PerModel limit",
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [{"quotaId": "GenerateRequestsPerMinutePerModel"}],
                            }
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

    s_indep = Settings(
        db_path=str(db_indep_file),
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
    )
    gp_indep = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(_indep_transport)),
    )
    resp = ProviderRouter(s_indep, db_indep, gemini=gp_indep, clock=lambda: fixed_now).generate(
        "indep pool fallback", operation="reconciliation"
    )
    assert resp.model == "gemini-2.5-flash"
    assert len(indep_calls) == 2


def test_usage_provenance_persisted_across_tables_dashboard_and_migration9(tmp_path: Path):
    fixed_now = datetime(2026, 12, 20, 18, 0, 0, tzinfo=timezone.utc)
    db_file = tmp_path / "provenance.db"
    db = Database(db_file)
    db.init_schema()
    _seed_model(db, "gemini-2.5-flash", rpm_limit=10, rpd_limit=50)

    responses = iter(
        [
            {"candidates": [{"content": {"parts": [{"text": "no metadata reply"}]}}]},
            {
                "candidates": [{"content": {"parts": [{"text": "partial metadata reply"}]}}],
                "usageMetadata": {"promptTokenCount": 33},
            },
            {
                "candidates": [{"content": {"parts": [{"text": "full metadata reply"}]}}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 8, "totalTokenCount": 20},
            },
        ]
    )

    gp = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=next(responses)))),
    )
    settings = Settings(
        db_path=str(db_file),
        api_token="prov-token-999",
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
    )
    router = ProviderRouter(settings, db, gemini=gp, clock=lambda: fixed_now)

    r_est = router.generate("prompt one for missing metadata", operation="reconciliation")
    r_part = router.generate("prompt two for partial metadata", operation="reconciliation")
    r_rep = router.generate("prompt three for full metadata", operation="reconciliation")

    assert r_est.usage_provenance == "estimated"
    assert r_part.usage_provenance == "partially_estimated"
    assert r_rep.usage_provenance == "provider_reported"

    with db.connect() as conn:
        res_provs = [r[0] for r in conn.execute("SELECT usage_provenance FROM quota_reservations ORDER BY reserved_at, rowid").fetchall()]
        led_provs = [r[0] for r in conn.execute("SELECT usage_provenance FROM usage_ledger ORDER BY id").fetchall()]
        ev_provs = [r[0] for r in conn.execute("SELECT usage_provenance FROM provider_call_events ORDER BY id").fetchall()]
    assert res_provs == ["estimated", "partially_estimated", "provider_reported"]
    assert led_provs == ["estimated", "partially_estimated", "provider_reported"]
    assert ev_provs == ["estimated", "partially_estimated", "provider_reported"]

    # Dashboard API surfaces exact provenance breakdowns
    client = TestClient(create_app(settings))
    sum_resp = client.get("/dashboard/api/summary", headers={"Authorization": f"Bearer {settings.api_token}"})
    assert sum_resp.status_code == 200
    prov_models = sum_resp.json()["providers"]["per_provider_model"]
    flash_m = next(m for m in prov_models if m["model_id"] == "gemini-2.5-flash")
    assert flash_m["provider_reported_calls"] == 1
    assert flash_m["partially_estimated_calls"] == 1
    assert flash_m["estimated_calls"] == 1
    assert flash_m["unknown_provenance_calls"] == 0

    # Migration 9 legacy upgrade: existing rows without provenance default honestly to 'unknown'
    mig_file = tmp_path / "mig8_to_mig9.db"
    db_m = Database(mig_file)
    db_m.init_schema()
    with db_m.connect() as conn:
        conn.execute("DELETE FROM schema_migrations WHERE version >= 9")
        conn.execute(
            "INSERT INTO usage_ledger (month_key, day_key, provider, model, requests_count, tokens_used, action_type, created_at) "
            "VALUES ('2026-12', '2026-12-20', 'gemini', 'gemini-2.5-flash', 1, 100, 'llm_call', '2026-12-20T00:00:00+00:00')"
        )
        conn.execute(
            "INSERT INTO provider_call_events (operation, provider, model_id, outcome, duration_ms, actual_tokens, estimated_input_tokens, used_fallback, created_at) "
            "VALUES ('llm_call', 'gemini', 'gemini-2.5-flash', 'success', 10, 100, 50, 0, '2026-12-20T00:00:00+00:00')"
        )
        conn.execute("UPDATE usage_ledger SET usage_provenance = 'unknown'")
        conn.execute("UPDATE provider_call_events SET usage_provenance = 'unknown'")
    db_m.init_schema()
    db_m.init_schema()
    with db_m.connect() as conn:
        migs = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
        assert migs == [1, 2, 3, 4, 5, 6, 7, 8, 9]
        assert conn.execute("PRAGMA quick_check").fetchall()[0][0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("SELECT usage_provenance FROM usage_ledger").fetchone()[0] == "unknown"
        assert conn.execute("SELECT usage_provenance FROM provider_call_events").fetchone()[0] == "unknown"


def test_readonly_snapshot_excludes_expired_undispatched_and_matches_post_cleanup(tmp_path: Path):
    now_dt = datetime(2026, 12, 20, 19, 0, 0, tzinfo=timezone.utc)
    past_iso = (now_dt - timedelta(seconds=30)).isoformat()
    exp_past_iso = (now_dt - timedelta(seconds=5)).isoformat()
    future_iso = (now_dt + timedelta(seconds=120)).isoformat()

    db_file = tmp_path / "ro_snap_acc.db"
    db = Database(db_file)
    db.init_schema()
    _seed_model(db, "gemini-2.5-flash", rpm_limit=5, rpd_limit=20)
    settings = Settings(db_path=str(db_file), gemini_rpd_limit=20)
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: now_dt)

    with db.connect() as conn:
        # 1. Expired UNDISPATCHED reservation -> MUST be excluded from read-only snapshots!
        conn.execute(
            """
            INSERT INTO quota_reservations (
                reservation_id, provider, model_id, quota_pool_id,
                project_scope, operation, state, requests_reserved,
                estimated_input_tokens, reserved_output_token_allowance,
                quota_day_key, month_key, counted_against_quota,
                reserved_at, expires_at, updated_at
            ) VALUES (
                'ro-exp-undisp', 'gemini', 'gemini-2.5-flash', 'gemini:default_project_pool',
                'default', 'reconciliation', 'reserved', 1,
                111, 200, '2026-12-20', '2026-12', 1,
                ?, ?, ?
            )
            """,
            (past_iso, exp_past_iso, past_iso),
        )
        # 2. Active dispatched reservation -> MUST be counted!
        conn.execute(
            """
            INSERT INTO quota_reservations (
                reservation_id, provider, model_id, quota_pool_id,
                project_scope, operation, state, requests_reserved,
                estimated_input_tokens, reserved_output_token_allowance,
                quota_day_key, month_key, counted_against_quota,
                reserved_at, dispatched_at, expires_at, updated_at
            ) VALUES (
                'ro-active-disp', 'gemini', 'gemini-2.5-flash', 'gemini:default_project_pool',
                'default', 'reconciliation', 'dispatched', 1,
                50, 100, '2026-12-20', '2026-12', 1,
                ?, ?, ?, ?
            )
            """,
            (past_iso, past_iso, future_iso, past_iso),
        )
        # 3. Unknown-outcome reservation with past expiry -> MUST stay conservatively counted!
        conn.execute(
            """
            INSERT INTO quota_reservations (
                reservation_id, provider, model_id, quota_pool_id,
                project_scope, operation, state, requests_reserved,
                estimated_input_tokens, reserved_output_token_allowance,
                quota_day_key, month_key, counted_against_quota,
                reserved_at, dispatched_at, expires_at, updated_at
            ) VALUES (
                'ro-unknown', 'gemini', 'gemini-2.5-flash', 'gemini:default_project_pool',
                'default', 'reconciliation', 'unknown_outcome', 1,
                70, 100, '2026-12-20', '2026-12', 1,
                ?, ?, ?, ?
            )
            """,
            (past_iso, past_iso, exp_past_iso, past_iso),
        )

    before_ro = ledger.get_usage_snapshot(model_id="gemini-2.5-flash", now_utc=now_dt, read_only=True)
    assert before_ro["model_rpm"] == 2
    assert before_ro["model_input_tpm"] == 120
    assert before_ro["model_rpd"] == 2
    assert before_ro["project_inflight"] == 2
    assert before_ro["monthly_requests"] == 2
    assert before_ro["monthly_tokens"] == 320  # (50+100) + (70+100)

    unrec = db.get_unrecorded_cloud_reservation_usage("2026-12", now_iso=now_dt.isoformat())
    assert unrec == {"requests": 2, "tokens": 320}

    # Verify read-only call did NOT mutate the expired reservation row in SQLite
    with db.connect() as conn:
        assert conn.execute("SELECT state FROM quota_reservations WHERE reservation_id = 'ro-exp-undisp'").fetchone()[0] == RESERVATION_STATE_RESERVED

    # Run explicit maintenance cleanup and assert read-only snapshot matches identically!
    ledger.recover_orphaned_reservations(now_utc=now_dt)
    with db.connect() as conn:
        assert conn.execute("SELECT state FROM quota_reservations WHERE reservation_id = 'ro-exp-undisp'").fetchone()[0] == RESERVATION_STATE_CANCELLED

    after_ro = ledger.get_usage_snapshot(model_id="gemini-2.5-flash", now_utc=now_dt, read_only=True)
    assert after_ro == before_ro
