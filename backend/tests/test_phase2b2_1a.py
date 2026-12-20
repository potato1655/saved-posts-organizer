from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.budget import get_budget_status
from app.config import Settings
from app.db import Database, StaleLeaseError
from app.models import PostCaptureRequest
from app.privacy import DependencyPrivacyRevokedError, PrivacyRevokedMidRunError, StaleEvidenceMidRunError
from app.providers.base import BudgetExceededError
from app.providers.model_catalog import (
    DEFAULT_GEMINI_QUOTA_POOL_ID,
    ModelCatalogEntry,
    load_configured_model_catalog,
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
)


def _seed_verified_model(
    db: Database,
    model_id: str = "gemini-2.5-flash",
    *,
    quota_pool_id: str = DEFAULT_GEMINI_QUOTA_POOL_ID,
    rpm_limit: int | None = None,
    tpm_limit: int | None = None,
    rpd_limit: int | None = None,
    priority_tier: int = 10,
) -> None:
    db.upsert_model_catalog_entry(
        ModelCatalogEntry(
            model_id=model_id,
            display_name=model_id,
            supports_vision=True,
            free_tier_eligible=True,
            verified=True,
            quota_pool_id=quota_pool_id,
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
            rpd_limit=rpd_limit,
            priority_tier=priority_tier,
            config_source="user_verified",
        ).to_db_dict()
    )


def test_dispatch_time_rpm_pacific_midnight_monthly_boundary_and_concurrent_dispatch(tmp_path: Path):
    db_file = tmp_path / "dispatch_time.db"
    db = Database(db_file)
    db.init_schema()
    _seed_verified_model(db, "gemini-2.5-flash")

    clock_state = {"now": datetime(2026, 12, 19, 10, 0, 0, tzinfo=timezone.utc)}
    settings = Settings(
        db_path=str(db_file),
        gemini_rpm_limit=1,
        gemini_rpd_limit=10,
        quota_reservation_ttl_seconds=120.0,
    )
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: clock_state["now"])

    # Exact Codex reproduction: t=0 reserve A, t=59 dispatch A, t=61 reserve & dispatch B -> MUST fail (2s apart!)
    r_a = ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=50)
    clock_state["now"] = datetime(2026, 12, 19, 10, 0, 59, tzinfo=timezone.utc)
    r_a_disp = ledger.mark_dispatched(r_a["reservation_id"])
    assert r_a_disp["state"] == RESERVATION_STATE_DISPATCHED

    clock_state["now"] = datetime(2026, 12, 19, 10, 1, 1, tzinfo=timezone.utc)  # t=61 (only 2s after t=59 dispatch!)
    with pytest.raises(QuotaRejectedError) as exc_b:
        ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=50)
    assert exc_b.value.reason == "rpm_limit_exceeded"

    # Settle A cleanly and advance past 60s from DISPATCH time (t=120 -> 61s after t=59)
    ledger.settle_reservation(r_a["reservation_id"], actual_total_tokens=70)
    clock_state["now"] = datetime(2026, 12, 19, 10, 2, 0, tzinfo=timezone.utc)
    r_b = ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=50)
    ledger.settle_reservation(ledger.mark_dispatched(r_b["reservation_id"])["reservation_id"], actual_total_tokens=70)

    # Pacific midnight crossing with RPD=1: reserve before midnight (23:59:50 PST), dispatch after midnight (00:00:05 PST)
    db_mid = Database(tmp_path / "midnight_rpd.db")
    db_mid.init_schema()
    _seed_verified_model(db_mid, "gemini-2.5-flash")
    mid_clock = {"now": datetime(2026, 12, 20, 7, 59, 50, tzinfo=timezone.utc)}  # 2026-12-19 23:59:50 PST
    s_mid = Settings(db_path=str(tmp_path / "midnight_rpd.db"), gemini_rpd_limit=1, quota_reservation_ttl_seconds=120.0)
    l_mid = TransactionalQuotaLedger(db_mid, s_mid, clock=lambda: mid_clock["now"])

    res_pre_mid = l_mid.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=40)
    assert res_pre_mid["quota_day_key"] == "2026-12-19"

    # Cross Pacific midnight before dispatch -> dispatch rebinds A to 2026-12-20, consuming 2026-12-20's 1/1 RPD!
    mid_clock["now"] = datetime(2026, 12, 20, 8, 0, 5, tzinfo=timezone.utc)  # 2026-12-20 00:00:05 PST
    disp_post_mid = l_mid.mark_dispatched(res_pre_mid["reservation_id"])
    assert disp_post_mid["quota_day_key"] == "2026-12-20"
    l_mid.settle_reservation(disp_post_mid["reservation_id"], actual_total_tokens=50)

    with pytest.raises(QuotaRejectedError) as exc_rpd:
        l_mid.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=40)
    assert exc_rpd.value.reason == "rpd_limit_exceeded"

    # Monthly boundary crossing: reserve 2026-12-31 23:59:50 UTC, dispatch 2027-01-01 00:00:05 UTC
    db_mon = Database(tmp_path / "month_cross.db")
    db_mon.init_schema()
    _seed_verified_model(db_mon, "gemini-2.5-flash")
    mon_clock = {"now": datetime(2026, 12, 31, 23, 59, 50, tzinfo=timezone.utc)}
    s_mon = Settings(
        db_path=str(tmp_path / "month_cross.db"),
        gemini_rpd_limit=10,
        monthly_request_budget=1,
        gemini_default_output_token_allowance=0,
    )
    l_mon = TransactionalQuotaLedger(db_mon, s_mon, clock=lambda: mon_clock["now"])
    r_m = l_mon.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=20)
    assert r_m["month_key"] == "2026-12"
    mon_clock["now"] = datetime(2027, 1, 1, 0, 0, 5, tzinfo=timezone.utc)
    r_m_disp = l_mon.mark_dispatched(r_m["reservation_id"])
    assert r_m_disp["month_key"] == "2027-01"
    l_mon.settle_reservation(r_m_disp["reservation_id"], actual_total_tokens=20)
    with pytest.raises(BudgetExceededError):
        l_mon.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=20)

    # Concurrent delayed dispatches when RPM tightened from 5 -> 1 before dispatch: strictly 1 succeeds!
    db_conc = Database(tmp_path / "conc_disp.db")
    db_conc.init_schema()
    _seed_verified_model(db_conc, "gemini-2.5-flash")
    fixed = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    s_loose = Settings(db_path=str(tmp_path / "conc_disp.db"), gemini_rpm_limit=5, quota_reservation_ttl_seconds=120.0)
    l_loose = TransactionalQuotaLedger(db_conc, s_loose, clock=lambda: fixed)
    delayed_ids = [l_loose.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=10)["reservation_id"] for _ in range(4)]

    # Limit tightened to 1 before dispatch!
    s_tight = Settings(db_path=str(tmp_path / "conc_disp.db"), gemini_rpm_limit=1, quota_reservation_ttl_seconds=120.0)
    disp_time = fixed + timedelta(seconds=5)

    def dispatch_worker(rid: str) -> str:
        w_db = Database(tmp_path / "conc_disp.db")
        w_ledger = TransactionalQuotaLedger(w_db, s_tight, clock=lambda: disp_time)
        try:
            w_ledger.mark_dispatched(rid)
            return "dispatched"
        except QuotaRejectedError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(dispatch_worker, delayed_ids))
    assert results.count("dispatched") == 1
    assert results.count("rejected") == 3


def test_bound_authorization_context_blocks_omitted_and_mismatched_dispatch_args(tmp_path: Path):
    db = Database(tmp_path / "bound_auth.db")
    db.init_schema()
    _seed_verified_model(db, "gemini-2.5-flash")
    _seed_verified_model(db, "gemini-2.5-pro")
    settings = Settings(db_path=str(tmp_path / "bound_auth.db"), gemini_rpd_limit=20)
    ledger = TransactionalQuotaLedger(db, settings)

    post_a, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/BOUND_A/", caption="Post A"))
    post_b, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/BOUND_B/", caption="Post B"))
    sim_b, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/BOUND_SIM/", caption="Sim"))
    db.update_post_fields(sim_b["id"], {"status": "analyzed", "ai_summary": "Safe sim"})

    # A. Reserve with related-post dependency, mark related post private, call mark_dispatched() WITH NO ARGS -> MUST FAIL!
    deps = [{"post_id": sim_b["id"], "privacy_revision": 1, "evidence_revision": 1}]
    res_dep = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        expected_privacy_revision=1,
        expected_evidence_revision=1,
        similar_post_dependencies=deps,
    )
    db.update_post_privacy(sim_b["id"], is_private=True)
    with pytest.raises(DependencyPrivacyRevokedError):
        ledger.mark_dispatched(res_dep["reservation_id"])
    assert ledger.get_reservation(res_dep["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # B. Reserve for post A, mark A private, call mark_dispatched(res_id, post_id=B) -> MUST REJECT mismatch!
    res_swap = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        expected_privacy_revision=1,
        expected_evidence_revision=1,
    )
    db.update_post_privacy(post_a["id"], is_private=True)
    with pytest.raises(QuotaRejectedError) as exc_swap:
        ledger.mark_dispatched(res_swap["reservation_id"], post_id=post_b["id"])
    assert exc_swap.value.reason == "authorization_context_mismatch"
    assert ledger.get_reservation(res_swap["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # C. Reserve for public post B, change operation / model / revision at dispatch -> MUST REJECT mismatch!
    for bad_kwargs in (
        {"operation": "vision_description"},
        {"model_id": "gemini-2.5-pro"},
        {"expected_privacy_revision": 99},
        {"expected_evidence_revision": 99},
    ):
        r_m = ledger.reserve_for_model(
            model_id="gemini-2.5-flash",
            operation="reconciliation",
            post_id=post_b["id"],
            expected_privacy_revision=1,
            expected_evidence_revision=1,
        )
        with pytest.raises(QuotaRejectedError) as exc_m:
            ledger.mark_dispatched(r_m["reservation_id"], **bad_kwargs)
        assert exc_m.value.reason == "authorization_context_mismatch"

    # D. Missing target post at dispatch fails closed even without expected_revisions
    post_del, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/BOUND_DEL/", caption="Del"))
    r_del = ledger.reserve_for_model(model_id="gemini-2.5-flash", post_id=post_del["id"])
    with db.connect() as conn:
        conn.execute("DELETE FROM posts WHERE id = ?", (post_del["id"],))
    with pytest.raises(StaleEvidenceMidRunError):
        ledger.mark_dispatched(r_del["reservation_id"])
    assert ledger.get_reservation(r_del["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # E. Lease replacement between reservation & dispatch fails closed EVEN if lease omitted from mark_dispatched()!
    lease1 = db.acquire_direct_job_lease(post_b["id"], worker_id="w1", lease_seconds=60)
    r_lease = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        post_id=post_b["id"],
        job_lease=lease1,
        expected_privacy_revision=1,
        expected_evidence_revision=1,
    )
    # Supersede lease1 by incrementing claim_generation in DB (simulating lease replacement)
    with db.connect() as conn:
        conn.execute(
            "UPDATE analysis_jobs SET claim_token = 'new-owner-token', claim_generation = claim_generation + 1 WHERE id = ?",
            (lease1.job_id,),
        )
    with pytest.raises(StaleLeaseError):
        ledger.mark_dispatched(r_lease["reservation_id"])  # omitted job_lease arg!
    assert ledger.get_reservation(r_lease["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED


def test_catalog_safety_strict_validation_unknown_limits_strictest_ceiling_and_mig7(tmp_path: Path):
    db_file = tmp_path / "catalog_safety.db"
    db = Database(db_file)
    db.init_schema()

    # 1. Built-in metadata defaults to unverified, non-free-tier, and NO fabricated verified_at
    for row in db.list_model_catalog_entries("gemini"):
        assert row["verified"] is False
        assert row["free_tier_eligible"] is False
        assert row["verified_at"] is None
        assert row["config_source"] == "builtin_metadata"

    ledger_unver = TransactionalQuotaLedger(db, Settings(db_path=str(db_file), gemini_rpm_limit=5))
    with pytest.raises(QuotaRejectedError) as exc_unver:
        ledger_unver.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=10)
    assert exc_unver.value.reason == "model_unverified"

    with pytest.raises(QuotaRejectedError) as exc_auto:
        ledger_unver.reserve_for_model(model_id=None, estimated_input_tokens=10)
    assert exc_auto.value.reason == "no_eligible_model"

    # 2. Strict parsing rejects malformed JSON strings like "false" -> True, bad ints, providers, pools, ops
    for bad_entry in (
        {"model_id": "m1", "verified": "false", "free_tier_eligible": True},  # caught or kept false, never True!
        {"model_id": "m2", "verified": "maybe"},
        {"model_id": "m3", "rpm_limit": 0},
        {"model_id": "m4", "rpm_limit": -3},
        {"model_id": "m5", "rpm_limit": True},
        {"model_id": "m6", "rpm_limit": 1.5},
        {"model_id": "m7", "provider": "openai"},
        {"model_id": "m8", "quota_pool_id": "invalid pool!"},
        {"model_id": "m9", "supported_operations": "reconciliation"},
        {"model_id": "m10", "is_paid_only": True, "free_tier_eligible": True},
    ):
        if bad_entry["model_id"] == "m1":
            parsed = ModelCatalogEntry.from_mapping(bad_entry)
            assert parsed.verified is False
        else:
            with pytest.raises(ValueError):
                ModelCatalogEntry.from_mapping(bad_entry)

    # Settings validation rejects malformed booleans and non-positive limits safely
    with pytest.raises(ValidationError):
        Settings(gemini_rpm_limit=0)
    with pytest.raises(ValidationError):
        Settings(gemini_tpm_limit=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Settings(gemini_allow_paid_models="not-a-bool")  # type: ignore[arg-type]

    # 3. Unknown quota limits (verified=True, free_tier=True, but rpm/tpm/rpd ALL None):
    _seed_verified_model(db, "gemini-2.5-flash")
    s_no_lims = Settings(db_path=str(db_file))
    l_no_lims = TransactionalQuotaLedger(db, s_no_lims)
    with pytest.raises(QuotaRejectedError) as exc_unk:
        l_no_lims.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=10)
    assert exc_unk.value.reason == "unknown_quota_limits"

    # Even with explicit allow_unknown_quota_dispatch=True, conservative inflight cap=1 prevents unlimited reservations!
    s_unk_opt = Settings(
        db_path=str(db_file),
        gemini_allow_unknown_quota_dispatch=True,
        gemini_unknown_quota_max_inflight=1,
    )
    l_unk_opt = TransactionalQuotaLedger(db, s_unk_opt)
    r_unk1 = l_unk_opt.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=10)
    with pytest.raises(QuotaRejectedError) as exc_inf:
        l_unk_opt.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=10)
    assert exc_inf.value.reason == "unknown_quota_inflight_cap"
    l_unk_opt.cancel_reservation(r_unk1["reservation_id"])

    # 4. Strictest ceiling wins: model RPM=99, application RPM=1 -> enforces RPM=1!
    _seed_verified_model(db, "gemini-2.5-flash", rpm_limit=99)
    s_app1 = Settings(db_path=str(db_file), gemini_rpm_limit=1)
    cat_app1 = load_configured_model_catalog(s_app1, db_entries=db.list_model_catalog_entries("gemini"))
    assert cat_app1["gemini-2.5-flash"].rpm_limit == 1
    l_app1 = TransactionalQuotaLedger(db, s_app1)
    l_app1.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=10)
    with pytest.raises(QuotaRejectedError) as exc_strict:
        l_app1.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=10)
    assert exc_strict.value.reason == "rpm_limit_exceeded"

    # 5. Migration 7 upgrade from existing Migration 6 DB clears ONLY uncustomized builtin seed, preserves user override!
    mig_db_file = tmp_path / "mig6_to_mig7.db"
    mig_db = Database(mig_db_file)
    mig_db.init_schema()
    with mig_db.connect() as conn:
        conn.execute("DELETE FROM schema_migrations WHERE version = 7")
        # Simulate Migration 6 fabricated defaults on flash-lite (uncustomized) vs user override on flash
        conn.execute(
            """
            UPDATE model_catalog
            SET verified = 1, free_tier_eligible = 1, verified_at = '2026-12-19T00:00:00+00:00',
                config_source = 'builtin_catalog', rpm_limit = NULL, tpm_limit = NULL, rpd_limit = NULL
            WHERE model_id = 'gemini-2.5-flash-lite'
            """
        )
        conn.execute(
            """
            UPDATE model_catalog
            SET verified = 1, free_tier_eligible = 1, verified_at = '2026-12-20T00:00:00+00:00',
                config_source = 'user_verified', rpm_limit = 7
            WHERE model_id = 'gemini-2.5-flash'
            """
        )
    mig_db.init_schema()
    mig_db.init_schema()

    lite_row = mig_db.get_model_catalog_entry("gemini-2.5-flash-lite")
    flash_row = mig_db.get_model_catalog_entry("gemini-2.5-flash")
    assert lite_row["verified"] is False
    assert lite_row["free_tier_eligible"] is False
    assert lite_row["verified_at"] is None
    assert flash_row["verified"] is True
    assert flash_row["free_tier_eligible"] is True
    assert flash_row["rpm_limit"] == 7
    assert flash_row["config_source"] == "user_verified"


def test_cooldown_revalidation_before_dispatch_and_project_accounting_across_pools(tmp_path: Path):
    db_file = tmp_path / "cooldown_project.db"
    db = Database(db_file)
    db.init_schema()
    _seed_verified_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_a", rpm_limit=10, rpd_limit=50)
    _seed_verified_model(db, "gemini-2.5-pro", quota_pool_id="gemini:pool_b", rpm_limit=10, rpd_limit=50)

    clock_state = {"now": datetime(2026, 12, 20, 14, 0, 0, tzinfo=timezone.utc)}
    settings = Settings(
        db_path=str(db_file),
        gemini_project_scope="proj-alpha",
        gemini_project_rpm_limit=2,
        gemini_project_rpd_limit=10,
    )
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: clock_state["now"])

    # 1. Cooldown revalidation at dispatch time: reserve A, apply 90s pool cooldown, mark_dispatched(A) MUST FAIL!
    res_a = ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=20)
    ledger.apply_failure_cooldown(
        provider="gemini",
        model_id="gemini-2.5-flash",
        quota_pool_id="gemini:pool_a",
        project_scope="proj-alpha",
        error_category="rate_limit",
        reason="429 shared pool limit",
        retry_after_seconds=90.0,
        quota_scope="pool",
        now_utc=clock_state["now"],
    )
    with pytest.raises(QuotaRejectedError) as exc_cd:
        ledger.mark_dispatched(res_a["reservation_id"])
    assert exc_cd.value.reason == "cooldown_pool"
    assert ledger.get_reservation(res_a["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # 2. Project-level accounting across distinct quota pools (pool_a and pool_b under proj-alpha, limit=2)
    clock_state["now"] = clock_state["now"] + timedelta(seconds=120)
    r1 = ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=20)  # pool_a (1/2 project RPM)
    r1 = ledger.mark_dispatched(r1["reservation_id"])
    r2 = ledger.reserve_for_model(model_id="gemini-2.5-pro", estimated_input_tokens=20)  # pool_b (2/2 project RPM)
    r2 = ledger.mark_dispatched(r2["reservation_id"])

    # Even on pool_b (model/pool limit = 10), project RPM=2 blocks a 3rd request!
    with pytest.raises(QuotaRejectedError) as exc_proj:
        ledger.reserve_for_model(model_id="gemini-2.5-pro", estimated_input_tokens=20)
    assert exc_proj.value.reason == "rpm_limit_exceeded"
    assert "proj-alpha" in str(exc_proj.value)


def test_failed_request_accounting_output_allowance_and_strict_state_machine(tmp_path: Path):
    db_file = tmp_path / "failed_fsm.db"
    db = Database(db_file)
    db.init_schema()
    _seed_verified_model(db, "gemini-2.5-flash")

    clock_state = {"now": datetime(2026, 12, 20, 16, 0, 0, tzinfo=timezone.utc)}
    settings = Settings(
        db_path=str(db_file),
        gemini_rpd_limit=10,
        monthly_request_budget=1,
        monthly_token_budget=500,
        gemini_default_output_token_allowance=200,
    )
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: clock_state["now"])

    # 1. Strict state machine rejects settle/fail on undispatched 'reserved' row
    r_fsm = ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=100, idempotency_key="fsm-k1")
    with pytest.raises(QuotaRejectedError) as exc_set_undisp:
        ledger.settle_reservation(r_fsm["reservation_id"], actual_total_tokens=100)
    assert exc_set_undisp.value.reason == "cannot_settle_undispatched"

    with pytest.raises(QuotaRejectedError) as exc_fail_undisp:
        ledger.fail_reservation(r_fsm["reservation_id"], error_category="service_overload", http_status=503)
    assert exc_fail_undisp.value.reason == "cannot_fail_undispatched"

    # Reusing idempotency key across incompatible context MUST fail cleanly
    with pytest.raises(QuotaRejectedError) as exc_ctx:
        ledger.reserve_for_model(model_id="gemini-2.5-flash", operation="reconciliation", estimated_input_tokens=100, idempotency_key="fsm-k1")
    assert exc_ctx.value.reason == "idempotency_key_context_mismatch"

    # Cancel r_fsm, then reuse cancelled idempotency key -> structured QuotaRejectedError (NO IntegrityError!)
    c_res = ledger.cancel_reservation(r_fsm["reservation_id"])
    assert c_res["state"] == RESERVATION_STATE_CANCELLED
    with pytest.raises(QuotaRejectedError) as exc_canc:
        ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=100, idempotency_key="fsm-k1")
    assert exc_canc.value.reason == "idempotency_key_cancelled"

    # 2. Failed request accounting: Monthly budget = 1, reserve & dispatch, HTTP 503 failure -> budget REMAINS 1/1!
    r_fail = ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=300, idempotency_key="fail-503")
    # Monthly tokens reserved = 300 input + 200 output allowance = 500
    assert ledger.get_usage_snapshot(model_id="gemini-2.5-flash")["monthly_tokens"] == 500
    assert get_budget_status(db, settings).monthly_requests_used == 1
    assert get_budget_status(db, settings).monthly_tokens_used == 500

    r_fail = ledger.mark_dispatched(r_fail["reservation_id"])
    # Duplicate mark_dispatched MUST be rejected cleanly!
    with pytest.raises(QuotaRejectedError) as exc_dup_disp:
        ledger.mark_dispatched(r_fail["reservation_id"])
    assert exc_dup_disp.value.reason == f"invalid_state_{RESERVATION_STATE_DISPATCHED}"

    ledger.fail_reservation(
        r_fail["reservation_id"],
        error_category="service_overload",
        http_status=503,
        retry_after_seconds=20.0,
        error_message="503 upstream overload",
        record_provider_event=True,
        quota_scope="provider",
    )
    # After cooldown expires, monthly request usage MUST still be 1/1 (preventing bypass via repeated 503s!)
    clock_state["now"] = clock_state["now"] + timedelta(seconds=60)
    assert get_budget_status(db, settings).monthly_requests_used == 1
    assert get_budget_status(db, settings).monthly_tokens_used == 300
    with pytest.raises(BudgetExceededError):
        ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=50, idempotency_key="fail-503-next")

    # 3. Output allowance replaces accurately with actual_total_tokens on settle (separate from input TPM)
    db2 = Database(tmp_path / "allowance.db")
    db2.init_schema()
    _seed_verified_model(db2, "gemini-2.5-flash")
    s2 = Settings(
        db_path=str(tmp_path / "allowance.db"),
        gemini_rpd_limit=10,
        gemini_tpm_limit=400,
        monthly_request_budget=5,
        monthly_token_budget=500,
        gemini_default_output_token_allowance=200,
    )
    l2 = TransactionalQuotaLedger(db2, s2, clock=lambda: clock_state["now"])
    r_alw = l2.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=300)
    assert l2.get_usage_snapshot(model_id="gemini-2.5-flash")["monthly_tokens"] == 500
    r_alw = l2.mark_dispatched(r_alw["reservation_id"])
    # Settle with 250 input + 100 output = 350 total -> monthly becomes 350 (<= 500), rolling input-TPM becomes 250 (<= 400)!
    l2.settle_reservation(r_alw["reservation_id"], actual_input_tokens=250, actual_output_tokens=100, actual_total_tokens=350)
    snap2 = l2.get_usage_snapshot(model_id="gemini-2.5-flash")
    assert snap2["monthly_tokens"] == 350
    assert snap2["model_input_tpm"] == 250
    # 150 budget remaining; requesting 100 input + 0 explicit output fits cleanly!
    r_alw2 = l2.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=100, estimated_output_tokens=0)
    assert r_alw2["state"] == RESERVATION_STATE_RESERVED
