from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from app.budget import get_budget_status
from app.config import Settings
from app.containment import AnalysisDispatchBlockedError
from app.db import Database, StaleLeaseError
from app.models import PostCaptureRequest
from app.privacy import DependencyPrivacyRevokedError, PrivacyRevokedMidRunError, StaleEvidenceMidRunError
from app.providers.base import BudgetExceededError, ProviderUnavailableError
from app.providers.model_catalog import (
    DEFAULT_GEMINI_QUOTA_POOL_ID,
    ModelCatalogEntry,
    is_model_eligible,
    load_configured_model_catalog,
    make_unverified_discovered_entry,
    rank_eligible_candidates,
)
from app.providers.quota_ledger import (
    RESERVATION_STATE_CANCELLED,
    RESERVATION_STATE_DISPATCHED,
    RESERVATION_STATE_FAILED,
    RESERVATION_STATE_RESERVED,
    RESERVATION_STATE_SETTLED,
    RESERVATION_STATE_UNKNOWN_OUTCOME,
    QuotaRejectedError,
    TransactionalQuotaLedger,
    _USPacificTimeZone,
    compute_quota_day_window,
    resolve_quota_timezone,
)


def test_offline_model_catalog_excludes_unknown_unverified_and_paid_models(tmp_path: Path):
    db = Database(tmp_path / "catalog.db")
    db.init_schema()

    # Migration 6/7 seeded known metadata only with unverified defaults and uninvented (None) limits
    rows = db.list_model_catalog_entries("gemini")
    ids = {r["model_id"] for r in rows}
    assert {"gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"}.issubset(ids)
    for r in rows:
        assert r["rpm_limit"] is None
        assert r["tpm_limit"] is None
        assert r["rpd_limit"] is None
        assert r["verified"] is False
        assert r["free_tier_eligible"] is False
        assert r["verified_at"] is None
        assert r["quota_pool_id"] == DEFAULT_GEMINI_QUOTA_POOL_ID

    # Explicitly verify baseline test entries so verified vs unverified distinction is tested cleanly
    for mid, tier in (("gemini-2.5-flash-lite", 10), ("gemini-2.5-flash", 20), ("gemini-2.5-pro", 30)):
        db.upsert_model_catalog_entry(
            ModelCatalogEntry(
                model_id=mid,
                display_name=mid,
                supports_vision=True,
                context_token_limit=1_048_576,
                output_token_limit=65_536,
                free_tier_eligible=True,
                verified=True,
                priority_tier=tier,
                config_source="user_verified",
            ).to_db_dict()
        )

    # Discovery metadata MUST NOT make an unknown model verified or free-tier eligible
    discovered = make_unverified_discovered_entry(
        "gemini-9.9-discovered",
        supports_vision=True,
        context_token_limit=2_000_000,
    )
    assert discovered.verified is False
    assert discovered.free_tier_eligible is False
    assert discovered.config_source == "discovery_unverified"
    db.upsert_model_catalog_entry(discovered.to_db_dict())

    # Paid-only model and text-only model stored in DB catalog
    paid_entry = ModelCatalogEntry(
        model_id="gemini-paid-ultra",
        display_name="Gemini Paid Ultra",
        supports_vision=True,
        free_tier_eligible=False,
        is_paid_only=True,
        verified=True,
        config_source="sqlite_catalog",
    )
    db.upsert_model_catalog_entry(paid_entry.to_db_dict())

    disabled_entry = ModelCatalogEntry(
        model_id="gemini-2.5-disabled",
        display_name="Disabled",
        supports_vision=True,
        free_tier_eligible=True,
        enabled=False,
        verified=True,
        config_source="sqlite_catalog",
    )
    db.upsert_model_catalog_entry(disabled_entry.to_db_dict())

    settings = Settings(db_path=str(tmp_path / "catalog.db"), gemini_rpm_limit=10)
    catalog = load_configured_model_catalog(settings, db_entries=db.list_model_catalog_entries("gemini"))

    assert is_model_eligible(catalog.get("gemini-nonexistent")) == (False, "unknown_model")
    assert is_model_eligible(catalog.get("gemini-9.9-discovered")) == (False, "model_unverified")
    assert is_model_eligible(catalog.get("gemini-paid-ultra")) == (False, "paid_model_disallowed")
    assert is_model_eligible(catalog.get("gemini-2.5-disabled")) == (False, "model_disabled")

    ranked = rank_eligible_candidates(
        catalog.values(),
        operation="vision_description",
        requires_vision=True,
        requires_json=True,
        estimated_input_tokens=500,
    )
    ranked_ids = [e.model_id for e in ranked]
    assert ranked_ids == ["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"]
    assert all(e.rpm_limit == 10 for e in ranked)

    # Exceeding model context limit rejects candidate cleanly
    assert is_model_eligible(catalog["gemini-2.5-flash"], estimated_input_tokens=2_000_000) == (
        False,
        "exceeds_context_limit",
    )


def test_concurrent_quota_reservations_never_oversubscribe(tmp_path: Path):
    db_file = tmp_path / "concurrent_quota.db"
    db = Database(db_file)
    db.init_schema()
    for mid in ("gemini-2.5-flash", "gemini-2.5-pro"):
        db.upsert_model_catalog_entry(
            ModelCatalogEntry(
                model_id=mid,
                display_name=mid,
                supports_vision=True,
                free_tier_eligible=True,
                verified=True,
                config_source="user_verified",
            ).to_db_dict()
        )
    db.upsert_model_catalog_entry(
        ModelCatalogEntry(
            model_id="gemini-2.5-flash",
            display_name="Gemini 2.5 Flash",
            supports_vision=True,
            free_tier_eligible=True,
            verified=True,
            quota_pool_id="gemini:shared_rpm3_pool",
            rpm_limit=3,
            tpm_limit=10_000,
            rpd_limit=50,
            config_source="test",
            verified_at="2026-12-19T00:00:00+00:00",
        ).to_db_dict()
    )

    fixed_now = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
    settings = Settings(db_path=str(db_file), gemini_model="gemini-2.5-flash")

    def worker(idx: int) -> str:
        # Separate DB handles simulating parallel workers sharing SQLite ledger
        w_db = Database(db_file)
        w_ledger = TransactionalQuotaLedger(w_db, settings, clock=lambda: fixed_now)
        try:
            res = w_ledger.reserve_for_model(
                model_id="gemini-2.5-flash",
                operation="reconciliation",
                estimated_input_tokens=100,
                idempotency_key=f"conc-{idx}",
            )
            return f"ok:{res['reservation_id']}"
        except QuotaRejectedError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(worker, range(12)))

    ok_results = [o for o in outcomes if o.startswith("ok:")]
    rej_results = [o for o in outcomes if o == "rejected"]
    assert len(ok_results) == 3
    assert len(rej_results) == 9

    snap = TransactionalQuotaLedger(db, settings, clock=lambda: fixed_now).get_usage_snapshot(
        model_id="gemini-2.5-flash",
        quota_pool_id="gemini:shared_rpm3_pool",
    )
    assert snap["pool_rpm"] == 3
    assert snap["model_rpm"] == 3


def test_rolling_60s_rpm_input_tpm_shared_pool_and_monthly_budget(tmp_path: Path):
    db = Database(tmp_path / "windows.db")
    db.init_schema()
    for mid in ("gemini-2.5-flash", "gemini-2.5-pro"):
        db.upsert_model_catalog_entry(
            ModelCatalogEntry(
                model_id=mid,
                display_name=mid,
                supports_vision=True,
                free_tier_eligible=True,
                verified=True,
                config_source="user_verified",
            ).to_db_dict()
        )

    clock_state = {"now": datetime(2026, 12, 19, 15, 0, 0, tzinfo=timezone.utc)}
    settings = Settings(
        db_path=str(tmp_path / "windows.db"),
        gemini_model="gemini-2.5-flash",
        gemini_rpm_limit=4,
        gemini_tpm_limit=1000,
        gemini_rpd_limit=10,
        gemini_default_output_token_allowance=0,
        monthly_request_budget=4,
        monthly_token_budget=2500,
    )
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: clock_state["now"])

    # 1. Reserve 600 input tokens on gemini-2.5-flash (pool = gemini:default_project_pool)
    r1 = ledger.reserve_for_model(model_id="gemini-2.5-flash", operation="reconciliation", estimated_input_tokens=600)
    r1 = ledger.mark_dispatched(r1["reservation_id"])
    # Settle with 600 input + 900 output tokens -> output tokens must NOT fill rolling 60s input-TPM!
    r1_settled = ledger.settle_reservation(
        r1["reservation_id"],
        actual_input_tokens=600,
        actual_output_tokens=900,
        actual_total_tokens=1500,
    )
    assert r1_settled["state"] == RESERVATION_STATE_SETTLED

    # Calling settle again with same reservation_id MUST be 100% idempotent (zero double-counting!)
    r1_dup = ledger.settle_reservation(r1["reservation_id"], actual_total_tokens=9999)
    assert r1_dup["actual_total_tokens"] == 1500
    assert get_budget_status(db, settings).monthly_requests_used == 1
    assert get_budget_status(db, settings).monthly_tokens_used == 1500

    # 2. Shared pool check: trying 450 input tokens on DIFFERENT model (gemini-2.5-pro) in same pool exceeds input TPM (600 + 450 > 1000)
    with pytest.raises(QuotaRejectedError) as exc_tpm:
        ledger.reserve_for_model(model_id="gemini-2.5-pro", operation="reconciliation", estimated_input_tokens=450)
    assert exc_tpm.value.reason == "input_tpm_limit_exceeded"

    # 250 input tokens succeeds because 600 + 250 <= 1000 AND 1500 + 250 <= 2500 monthly tokens
    r2 = ledger.reserve_for_model(model_id="gemini-2.5-pro", operation="reconciliation", estimated_input_tokens=250)
    assert r2["model_id"] == "gemini-2.5-pro"

    # Cancel undispatched r2 -> releases both pool input-TPM and uncommitted monthly reserve!
    r2_cancelled = ledger.cancel_reservation(r2["reservation_id"])
    assert r2_cancelled["state"] == RESERVATION_STATE_CANCELLED
    assert r2_cancelled["counted_against_quota"] is False

    # 3. Slide clock forward 61 seconds -> r1 drops out of rolling 60s input-TPM & RPM window!
    clock_state["now"] = clock_state["now"] + timedelta(seconds=61)
    snap_after = ledger.get_usage_snapshot(model_id="gemini-2.5-flash")
    assert snap_after["pool_rpm"] == 0
    assert snap_after["pool_input_tpm"] == 0
    assert snap_after["pool_rpd"] == 1  # daily count still counts r1 today!
    assert snap_after["monthly_requests"] == 1
    assert snap_after["monthly_tokens"] == 1500

    # 4. Monthly token budget enforcement: reserve 900 (1500+900=2400 <= 2500), then 200 exceeds 2500!
    r3 = ledger.reserve_for_model(model_id="gemini-2.5-flash", operation="reconciliation", estimated_input_tokens=900)
    with pytest.raises(BudgetExceededError):
        ledger.reserve_for_model(model_id="gemini-2.5-flash", operation="reconciliation", estimated_input_tokens=200)
    ledger.cancel_reservation(r3["reservation_id"])


def test_pacific_daily_reset_and_dst_transitions(tmp_path: Path):
    db = Database(tmp_path / "dst.db")
    db.init_schema()
    db.upsert_model_catalog_entry(
        ModelCatalogEntry(
            model_id="gemini-2.5-flash",
            display_name="Gemini 2.5 Flash",
            supports_vision=True,
            free_tier_eligible=True,
            verified=True,
            config_source="user_verified",
        ).to_db_dict()
    )

    # Check Windows/stdlib Pacific DST behavior cleanly for Spring Forward (23h) and Fall Back (25h)
    tz = resolve_quota_timezone("America/Los_Angeles")
    assert tz is not None
    pac_fallback = _USPacificTimeZone()

    # Spring Forward 2026-03-08: 07:59:59Z is still 2026-03-07 23:59:59 PST; 08:00:00Z becomes 2026-03-08 00:00:00 PST (23h day -> 2026-03-09 07:00Z)
    dk_before, _, _ = compute_quota_day_window(datetime(2026, 3, 8, 7, 59, 59, tzinfo=timezone.utc), "America/Los_Angeles")
    dk_spring, st_spring, nx_spring = compute_quota_day_window(datetime(2026, 3, 8, 8, 0, 0, tzinfo=timezone.utc), "America/Los_Angeles")
    assert dk_before == "2026-03-07"
    assert dk_spring == "2026-03-08"
    assert (nx_spring - st_spring) == timedelta(hours=23)
    # Direct fallback check matches
    assert datetime(2026, 3, 8, 8, 0, tzinfo=timezone.utc).astimezone(pac_fallback).strftime("%Y-%m-%d") == "2026-03-08"

    # Fall Back 2026-11-01: 07:00Z to 2026-11-02 08:00Z is 25 hours
    dk_fall, st_fall, nx_fall = compute_quota_day_window(datetime(2026, 11, 1, 7, 0, 0, tzinfo=timezone.utc), "America/Los_Angeles")
    dk_after_fall, _, _ = compute_quota_day_window(datetime(2026, 11, 2, 8, 0, 0, tzinfo=timezone.utc), "America/Los_Angeles")
    assert dk_fall == "2026-11-01"
    assert (nx_fall - st_fall) == timedelta(hours=25)
    assert dk_after_fall == "2026-11-02"

    # Verify RPD=1 resets across Pacific midnight on DST Spring-Forward boundary
    clock_state = {"now": datetime(2026, 3, 8, 8, 5, 0, tzinfo=timezone.utc)}  # 00:05 PST on 2026-03-08
    settings = Settings(
        db_path=str(tmp_path / "dst.db"),
        gemini_rpd_limit=1,
        gemini_quota_reset_timezone="America/Los_Angeles",
    )
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: clock_state["now"])

    r1 = ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=50)
    ledger.settle_reservation(ledger.mark_dispatched(r1["reservation_id"])["reservation_id"], actual_total_tokens=60)

    # At 23:30 PDT on 2026-03-08 (= 2026-03-09 06:30 UTC), STILL same quota day -> blocked!
    clock_state["now"] = datetime(2026, 3, 9, 6, 30, 0, tzinfo=timezone.utc)
    with pytest.raises(QuotaRejectedError) as exc_rpd:
        ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=50)
    assert exc_rpd.value.reason == "rpd_limit_exceeded"
    assert exc_rpd.value.error_category == "daily_quota_exhausted"

    # At 00:01 PDT on 2026-03-09 (= 2026-03-09 07:01 UTC), resets cleanly!
    clock_state["now"] = datetime(2026, 3, 9, 7, 1, 0, tzinfo=timezone.utc)
    r2 = ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=50)
    assert r2["quota_day_key"] == "2026-03-09"


def test_expiry_crash_recovery_unknown_outcomes_and_cooldown_persistence(tmp_path: Path):
    db_file = tmp_path / "recovery_cooldown.db"
    db = Database(db_file)
    db.init_schema()
    for mid in ("gemini-2.5-flash", "gemini-2.5-pro"):
        db.upsert_model_catalog_entry(
            ModelCatalogEntry(
                model_id=mid,
                display_name=mid,
                supports_vision=True,
                free_tier_eligible=True,
                verified=True,
                config_source="user_verified",
            ).to_db_dict()
        )

    clock_state = {"now": datetime(2026, 12, 19, 10, 0, 0, tzinfo=timezone.utc)}
    settings = Settings(
        db_path=str(db_file),
        gemini_rpm_limit=5,
        gemini_rpd_limit=10,
        quota_reservation_ttl_seconds=30.0,
    )
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: clock_state["now"])

    # 1. Undispatched reservation expires after TTL -> automatically cancelled & releases quota!
    r_undisp = ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=100, ttl_seconds=20.0)
    assert r_undisp["state"] == RESERVATION_STATE_RESERVED

    # 2. Dispatched reservation expires (simulating crash mid-HTTP) -> transitions to unknown_outcome & STAYS counted!
    r_disp = ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=100, ttl_seconds=20.0)
    r_disp = ledger.mark_dispatched(r_disp["reservation_id"], dispatch_timeout_seconds=25.0)
    assert r_disp["state"] == RESERVATION_STATE_DISPATCHED

    clock_state["now"] = clock_state["now"] + timedelta(seconds=30)
    recov = ledger.recover_orphaned_reservations()
    assert recov["released_undispatched"] == 1
    assert recov["marked_unknown_outcome"] == 1

    assert ledger.get_reservation(r_undisp["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED
    assert ledger.get_reservation(r_undisp["reservation_id"])["counted_against_quota"] is False
    unk = ledger.get_reservation(r_disp["reservation_id"])
    assert unk["state"] == RESERVATION_STATE_UNKNOWN_OUTCOME
    assert unk["counted_against_quota"] is True

    # Conservative accounting keeps r_disp counted (1/2) while r_undisp was released!
    snap = ledger.get_usage_snapshot(model_id="gemini-2.5-flash")
    assert snap["pool_rpm"] == 1
    assert snap["pool_rpd"] == 1
    assert snap["monthly_requests"] == 1

    # Can also settle an unknown_outcome reservation once delayed reconciliation arrives (still no double count)
    r_disp_settled = ledger.settle_reservation(r_disp["reservation_id"], actual_total_tokens=140)
    assert r_disp_settled["state"] == RESERVATION_STATE_SETTLED
    assert get_budget_status(db, settings).monthly_requests_used == 1
    assert get_budget_status(db, settings).monthly_tokens_used == 140

    # 3. Unknown quota failure scope -> blocks entire provider (does NOT drain alternative models) & persists across restart!
    r_fail = ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=100)
    r_fail = ledger.mark_dispatched(r_fail["reservation_id"])
    failed = ledger.fail_reservation(
        r_fail["reservation_id"],
        error_category="rate_limit",
        http_status=429,
        retry_after_seconds=90.0,
        error_message="429 too many requests key=AIzaSecretLeakCheck",
        record_provider_event=True,
        quota_scope="unknown",
    )
    assert failed["state"] == RESERVATION_STATE_FAILED
    assert failed["counted_against_quota"] is True
    bstat_after_fail = get_budget_status(db, settings)
    assert bstat_after_fail.monthly_requests_used == 2  # 1 settled + 1 post-dispatch failed both count against budget
    assert bstat_after_fail.total_llm_requests_used == 1  # failed did NOT write usage_ledger

    # Simulate process restart with new Database & ledger instance
    db_restarted = Database(db_file)
    ledger_restarted = TransactionalQuotaLedger(
        db_restarted,
        settings,
        clock=lambda: clock_state["now"] + timedelta(seconds=10),
    )
    persisted_cd = ledger_restarted.list_active_cooldowns()
    assert len(persisted_cd) == 1
    assert persisted_cd[0]["scope"] == "provider"
    assert persisted_cd[0]["quota_scope_unknown"] is True
    assert "AIzaSecretLeakCheck" not in persisted_cd[0]["reason"]

    # Different model MUST STILL be blocked because quota_scope="unknown" protects against draining alternatives!
    with pytest.raises((AnalysisDispatchBlockedError, QuotaRejectedError)) as exc_cd:
        ledger_restarted.reserve_for_model(model_id="gemini-2.5-pro", estimated_input_tokens=50)
    assert "AIzaSecretLeakCheck" not in str(exc_cd.value)

    # After Retry-After elapses, cooldown clears cleanly
    ledger_after = TransactionalQuotaLedger(
        db_restarted,
        settings,
        clock=lambda: clock_state["now"] + timedelta(seconds=120),
    )
    res_ok = ledger_after.reserve_for_model(model_id="gemini-2.5-pro", estimated_input_tokens=50)
    assert res_ok["state"] == RESERVATION_STATE_RESERVED

    # Pool-scoped cooldown blocks another model in same pool with QuotaRejectedError(reason="cooldown_pool")
    r_pool_fail = ledger_after.mark_dispatched(res_ok["reservation_id"])
    ledger_after.fail_reservation(
        r_pool_fail["reservation_id"],
        error_category="rate_limit",
        http_status=429,
        retry_after_seconds=45.0,
        error_message="Shared pool rate limit",
        quota_scope="pool",
    )
    with pytest.raises(QuotaRejectedError) as exc_pool_cd:
        ledger_after.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=50)
    assert exc_pool_cd.value.reason == "cooldown_pool"

    # Auth error sets requires_manual_action=True provider cooldown
    ledger_after2 = TransactionalQuotaLedger(
        db_restarted,
        settings,
        clock=lambda: clock_state["now"] + timedelta(seconds=200),
    )
    r_auth = ledger_after2.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=50)
    r_auth = ledger_after2.mark_dispatched(r_auth["reservation_id"])
    ledger_after2.fail_reservation(
        r_auth["reservation_id"],
        error_category="auth_error",
        http_status=401,
        error_message="API key not valid",
        quota_scope="provider",
    )
    with pytest.raises((AnalysisDispatchBlockedError, QuotaRejectedError)) as exc_auth:
        ledger_after2.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=50)
    assert exc_auth.value.requires_manual_action is True
    assert any(c["error_category"] == "auth_error" and c["requires_manual_action"] for c in ledger_after2.list_active_cooldowns())


def test_quota_guards_containment_privacy_dependencies_evidence_and_lease_loss(tmp_path: Path):
    db = Database(tmp_path / "guards.db")
    db.init_schema()
    db.upsert_model_catalog_entry(
        ModelCatalogEntry(
            model_id="gemini-2.5-flash",
            display_name="Gemini 2.5 Flash",
            supports_vision=True,
            free_tier_eligible=True,
            verified=True,
            config_source="user_verified",
        ).to_db_dict()
    )

    post_pub, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/QGUARD_PUB/", caption="Public post"))
    sim_post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/QGUARD_SIM/", caption="Similar"))
    db.update_post_fields(sim_post["id"], {"status": "analyzed", "ai_summary": "Safe summary"})

    # 1. ENABLE_BACKGROUND_WORKER=false blocks quota reservation
    s_disabled = Settings(db_path=str(tmp_path / "guards.db"), enable_background_worker=False)
    with pytest.raises(AnalysisDispatchBlockedError):
        TransactionalQuotaLedger(db, s_disabled).reserve_for_model(
            model_id="gemini-2.5-flash",
            post_id=post_pub["id"],
        )

    # 2. LOCAL_ONLY_MODE=true blocks cloud quota reservation
    s_local = Settings(db_path=str(tmp_path / "guards.db"), local_only_mode=True)
    with pytest.raises(ProviderUnavailableError):
        TransactionalQuotaLedger(db, s_local).reserve_for_model(
            model_id="gemini-2.5-flash",
            post_id=post_pub["id"],
        )

    # 3. Manual pause blocks quota reservation
    s_en = Settings(db_path=str(tmp_path / "guards.db"), enable_background_worker=True, gemini_rpd_limit=10)
    ledger = TransactionalQuotaLedger(db, s_en)
    db.set_analysis_paused(True, "Testing pause")
    with pytest.raises(AnalysisDispatchBlockedError):
        ledger.reserve_for_model(model_id="gemini-2.5-flash", post_id=post_pub["id"])
    db.set_analysis_paused(False)

    # 4. Privacy revocation BEFORE mark_dispatched cancels undispatched reservation cleanly!
    res_priv = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        post_id=post_pub["id"],
        expected_privacy_revision=1,
        expected_evidence_revision=1,
    )
    db.update_post_privacy(post_pub["id"], is_private=True)
    with pytest.raises(PrivacyRevokedMidRunError):
        ledger.mark_dispatched(
            res_priv["reservation_id"],
            post_id=post_pub["id"],
            expected_privacy_revision=1,
            expected_evidence_revision=1,
        )
    assert ledger.get_reservation(res_priv["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED
    assert ledger.get_reservation(res_priv["reservation_id"])["counted_against_quota"] is False

    # 5. Dependency privacy revocation BEFORE mark_dispatched cancels reservation cleanly!
    post_pub2, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/QGUARD_PUB2/", caption="Public 2"))
    deps = [{"post_id": sim_post["id"], "privacy_revision": 1, "evidence_revision": 1}]
    res_dep = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        post_id=post_pub2["id"],
        expected_privacy_revision=1,
        expected_evidence_revision=1,
        similar_post_dependencies=deps,
    )
    db.update_post_privacy(sim_post["id"], is_private=True)
    with pytest.raises(DependencyPrivacyRevokedError):
        ledger.mark_dispatched(
            res_dep["reservation_id"],
            post_id=post_pub2["id"],
            expected_privacy_revision=1,
            expected_evidence_revision=1,
            similar_post_dependencies=deps,
        )
    assert ledger.get_reservation(res_dep["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # 6. Evidence change BEFORE mark_dispatched raises StaleEvidenceMidRunError & cancels reservation!
    res_ev = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        post_id=post_pub2["id"],
        expected_privacy_revision=1,
        expected_evidence_revision=1,
    )
    db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/QGUARD_PUB2/", caption="Materially updated caption"))
    with pytest.raises(StaleEvidenceMidRunError):
        ledger.mark_dispatched(
            res_ev["reservation_id"],
            post_id=post_pub2["id"],
            expected_privacy_revision=1,
            expected_evidence_revision=1,
        )
    assert ledger.get_reservation(res_ev["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # 7. Lease loss: blocked BEFORE dispatch (cancels reservation), whereas AFTER dispatch settles usage WITHOUT publishing stale analysis!
    lease = db.acquire_direct_job_lease(post_pub2["id"], worker_id="worker-lease-test", lease_seconds=60)
    res_lease_pre = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        post_id=post_pub2["id"],
        job_lease=lease,
        expected_privacy_revision=1,
        expected_evidence_revision=2,
    )
    res_lease_post = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        post_id=post_pub2["id"],
        job_lease=lease,
        expected_privacy_revision=1,
        expected_evidence_revision=2,
    )
    res_lease_post = ledger.mark_dispatched(
        res_lease_post["reservation_id"],
        post_id=post_pub2["id"],
        job_lease=lease,
        expected_privacy_revision=1,
        expected_evidence_revision=2,
    )
    # Supersede/release lease
    db.reschedule_job(
        lease.job_id,
        "2026-12-20T00:00:00+00:00",
        "lease lost",
        claim_token=lease.claim_token,
        claim_generation=lease.claim_generation,
    )
    with pytest.raises(StaleLeaseError):
        ledger.mark_dispatched(
            res_lease_pre["reservation_id"],
            post_id=post_pub2["id"],
            job_lease=lease,
        )
    assert ledger.get_reservation(res_lease_pre["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # Post-dispatch usage STILL settles cleanly!
    settled_after_lease_loss = ledger.settle_reservation(res_lease_post["reservation_id"], actual_total_tokens=222)
    assert settled_after_lease_loss["state"] == RESERVATION_STATE_SETTLED
    assert get_budget_status(db, s_en).monthly_tokens_used == 222
    # While publish_analysis_atomically stays blocked by StaleLeaseError
    with pytest.raises(StaleLeaseError):
        db.publish_analysis_atomically(post_pub2["id"], {"status": "analyzed"}, job_lease=lease)


def test_migration_v6_idempotency_and_existing_data_preservation(tmp_path: Path):
    db_file = tmp_path / "mig6_preserve.db"
    db = Database(db_file)
    db.init_schema()
    for mid in ("gemini-2.5-flash", "gemini-2.5-pro"):
        db.upsert_model_catalog_entry(
            ModelCatalogEntry(
                model_id=mid,
                display_name=mid,
                supports_vision=True,
                free_tier_eligible=True,
                verified=True,
                config_source="user_verified",
            ).to_db_dict()
        )
    p, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/MIG6_KEEP/", caption="Preserve me"))
    db.record_usage("gemini", "gemini-2.5-flash", tokens_used=321, post_id=p["id"])

    # Simulate pre-v6 schema_migrations state while preserving rows, then re-run init_schema twice
    with db.connect() as conn:
        conn.execute("DELETE FROM schema_migrations WHERE version = 6")
        conn.execute("DELETE FROM model_catalog")

    db.init_schema()
    db.init_schema()

    with db.connect() as conn:
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        migs = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
        assert migs == [1, 2, 3, 4, 5, 6, 7, 8, 9]
        assert db.get_post(p["id"])["caption"] == "Preserve me"
        assert db.get_monthly_usage(providers=("gemini",)) == {"requests": 1, "tokens": 321}
        assert len(db.list_model_catalog_entries("gemini")) >= 3
