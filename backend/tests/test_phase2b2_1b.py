from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.config import Settings
from app.db import Database, StaleLeaseError
from app.models import PostCaptureRequest
from app.privacy import DependencyPrivacyRevokedError, StaleEvidenceMidRunError
from app.providers.model_catalog import DEFAULT_GEMINI_QUOTA_POOL_ID, ModelCatalogEntry
from app.providers.quota_ledger import (
    RESERVATION_STATE_CANCELLED,
    RESERVATION_STATE_DISPATCHED,
    RESERVATION_STATE_RESERVED,
    RESERVATION_STATE_UNKNOWN_OUTCOME,
    QuotaRejectedError,
    TransactionalQuotaLedger,
)


def _seed_verified_model(
    db: Database,
    model_id: str = "gemini-2.5-flash",
    *,
    provider: str = "gemini",
    quota_pool_id: str = DEFAULT_GEMINI_QUOTA_POOL_ID,
    supports_vision: bool = True,
    supports_structured_json: bool = True,
    rpm_limit: int | None = 10,
    tpm_limit: int | None = 50_000,
    rpd_limit: int | None = 100,
    priority_tier: int = 10,
) -> None:
    db.upsert_model_catalog_entry(
        ModelCatalogEntry(
            model_id=model_id,
            display_name=model_id,
            provider=provider,
            supports_text=True,
            supports_vision=supports_vision,
            supports_structured_json=supports_structured_json,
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


def test_complete_idempotency_context_validation_and_canonical_dependency_ordering(tmp_path: Path):
    db_file = tmp_path / "idem_ctx.db"
    db = Database(db_file)
    db.init_schema()
    _seed_verified_model(db, "gemini-2.5-flash", rpm_limit=5, rpd_limit=20)
    _seed_verified_model(db, "gemini-2.5-pro", rpm_limit=5, rpd_limit=20, priority_tier=20)

    post_a, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/IDEM_A/", caption="Post A"))
    post_b, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/IDEM_B/", caption="Post B"))
    post_c, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/IDEM_C/", caption="Post C"))
    lease1 = db.acquire_direct_job_lease(post_a["id"], worker_id="w1", lease_seconds=60)

    settings = Settings(db_path=str(db_file), gemini_rpd_limit=20)
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: datetime(2026, 12, 20, 15, 0, 0, tzinfo=timezone.utc))

    # 1. Exact Codex repro: reserve A with key="one" & no deps -> repeat with post B dependency MUST reject!
    r_one = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        job_lease=lease1,
        estimated_input_tokens=100,
        estimated_output_tokens=200,
        idempotency_key="one",
    )
    assert r_one["bound_context_hash"]
    with pytest.raises(QuotaRejectedError) as exc_dep_added:
        ledger.reserve_for_model(
            model_id="gemini-2.5-flash",
            operation="reconciliation",
            post_id=post_a["id"],
            job_lease=lease1,
            similar_post_dependencies=[{"post_id": post_b["id"], "privacy_revision": 1, "evidence_revision": 1}],
            estimated_input_tokens=100,
            estimated_output_tokens=200,
            idempotency_key="one",
        )
    assert exc_dep_added.value.reason == "idempotency_key_context_mismatch"

    # Making B private afterward and dispatching r_one still dispatches safely because r_one had NO dependency on B,
    # whereas calling mark_dispatched WITH similar_post_dependencies=[B] is rejected!
    db.update_post_privacy(post_b["id"], is_private=True)
    with pytest.raises(QuotaRejectedError) as exc_md_dep:
        ledger.mark_dispatched(
            r_one["reservation_id"],
            similar_post_dependencies=[{"post_id": post_b["id"], "privacy_revision": 1, "evidence_revision": 1}],
        )
    assert exc_md_dep.value.reason == "authorization_context_mismatch"
    assert ledger.get_reservation(r_one["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # Reset B back to public cleanly with bumped privacy_revision
    post_b = db.update_post_privacy(post_b["id"], is_private=False, confirmed_by_user=True)
    assert post_b is not None

    # 2. Mismatched claim_token, claim_generation, output allowance, requires_vision, requires_json, project_scope
    base_res = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        requires_vision=False,
        requires_json=True,
        post_id=post_a["id"],
        job_lease=lease1,
        estimated_input_tokens=100,
        estimated_output_tokens=250,
        idempotency_key="ctx-strict",
    )

    # Create a dedicated post & lease for testing live claim_token and claim_generation changes cleanly
    post_l, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/IDEM_LEASE/", caption="Lease test"))
    lease_l = db.acquire_direct_job_lease(post_l["id"], worker_id="w-l1", lease_seconds=60)
    r_lease_base = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_l["id"],
        job_lease=lease_l,
        estimated_input_tokens=100,
        idempotency_key="ctx-lease-id",
    )
    assert r_lease_base["bound_claim_token"] == lease_l.claim_token
    assert r_lease_base["bound_claim_generation"] == lease_l.claim_generation

    # Valid new claim_token only (same job_id, same claim_generation) -> MUST reject idempotency reuse
    with db.connect() as conn:
        conn.execute("UPDATE analysis_jobs SET claim_token = 'other-token' WHERE id = ?", (lease_l.job_id,))
    with pytest.raises(QuotaRejectedError) as exc_tok:
        ledger.reserve_for_model(
            model_id="gemini-2.5-flash",
            operation="reconciliation",
            post_id=post_l["id"],
            job_lease={"job_id": lease_l.job_id, "claim_token": "other-token", "claim_generation": lease_l.claim_generation},
            estimated_input_tokens=100,
            idempotency_key="ctx-lease-id",
        )
    assert exc_tok.value.reason == "idempotency_key_context_mismatch"

    # Valid new claim_generation only (same job_id, same claim_token) -> MUST reject idempotency reuse
    with db.connect() as conn:
        conn.execute(
            "UPDATE analysis_jobs SET claim_token = ?, claim_generation = ? WHERE id = ?",
            (lease_l.claim_token, lease_l.claim_generation + 1, lease_l.job_id),
        )
    with pytest.raises(QuotaRejectedError) as exc_gen:
        ledger.reserve_for_model(
            model_id="gemini-2.5-flash",
            operation="reconciliation",
            post_id=post_l["id"],
            job_lease={"job_id": lease_l.job_id, "claim_token": lease_l.claim_token, "claim_generation": lease_l.claim_generation + 1},
            estimated_input_tokens=100,
            idempotency_key="ctx-lease-id",
        )
    assert exc_gen.value.reason == "idempotency_key_context_mismatch"

    with pytest.raises(QuotaRejectedError) as exc_out:
        ledger.reserve_for_model(
            model_id="gemini-2.5-flash",
            operation="reconciliation",
            requires_vision=False,
            requires_json=True,
            post_id=post_a["id"],
            job_lease=lease1,
            estimated_input_tokens=100,
            estimated_output_tokens=300,
            idempotency_key="ctx-strict",
        )
    assert exc_out.value.reason == "idempotency_key_context_mismatch"

    with pytest.raises(QuotaRejectedError) as exc_vis:
        ledger.reserve_for_model(
            model_id="gemini-2.5-flash",
            operation="reconciliation",
            requires_vision=True,
            requires_json=True,
            post_id=post_a["id"],
            job_lease=lease1,
            estimated_input_tokens=100,
            estimated_output_tokens=250,
            idempotency_key="ctx-strict",
        )
    assert exc_vis.value.reason == "idempotency_key_context_mismatch"

    with pytest.raises(QuotaRejectedError) as exc_json:
        ledger.reserve_for_model(
            model_id="gemini-2.5-flash",
            operation="reconciliation",
            requires_vision=False,
            requires_json=False,
            post_id=post_a["id"],
            job_lease=lease1,
            estimated_input_tokens=100,
            estimated_output_tokens=250,
            idempotency_key="ctx-strict",
        )
    assert exc_json.value.reason == "idempotency_key_context_mismatch"

    with pytest.raises(QuotaRejectedError) as exc_proj:
        ledger.reserve_for_model(
            model_id="gemini-2.5-flash",
            operation="reconciliation",
            requires_vision=False,
            requires_json=True,
            post_id=post_a["id"],
            job_lease=lease1,
            project_scope="alt-proj",
            estimated_input_tokens=100,
            estimated_output_tokens=250,
            idempotency_key="ctx-strict",
        )
    assert exc_proj.value.reason == "idempotency_key_context_mismatch"

    # 3. Equivalent reordered dependencies ([B, C] vs [C, B], and IDs vs dicts) reuse same reservation cleanly!
    deps_bc = [
        {"post_id": post_b["id"], "privacy_revision": post_b["privacy_revision"], "evidence_revision": post_b["evidence_revision"]},
        {"post_id": post_c["id"], "privacy_revision": post_c["privacy_revision"], "evidence_revision": post_c["evidence_revision"]},
    ]
    deps_cb = list(reversed(deps_bc))

    r_reord_1 = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        similar_post_ids=[post_c["id"], post_b["id"]],
        similar_post_dependencies=deps_bc,
        estimated_input_tokens=120,
        idempotency_key="reord-deps",
    )
    r_reord_2 = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        similar_post_ids=[post_b["id"], post_c["id"]],
        similar_post_dependencies=deps_cb,
        estimated_input_tokens=120,
        idempotency_key="reord-deps",
    )
    assert r_reord_2["reservation_id"] == r_reord_1["reservation_id"]
    assert r_reord_2["bound_context_hash"] == r_reord_1["bound_context_hash"]
    # Zero private text leaked into stored dependency metadata
    for dep in r_reord_1["bound_similar_dependencies"]:
        assert set(dep.keys()) == {"post_id", "privacy_revision", "evidence_revision"}


def test_pool_reassignment_and_catalog_capability_changes_before_dispatch(tmp_path: Path):
    db_file = tmp_path / "pool_reassign.db"
    db = Database(db_file)
    db.init_schema()
    db.upsert_quota_pool("gemini:pool_1", rpm_limit=5, rpd_limit=50)
    db.upsert_quota_pool("gemini:pool_2", rpm_limit=1, rpd_limit=50)

    _seed_verified_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_1", supports_vision=True, rpm_limit=5)
    _seed_verified_model(db, "gemini-2.5-pro", quota_pool_id="gemini:pool_2", supports_vision=True, rpm_limit=5)

    settings = Settings(db_path=str(db_file), gemini_rpd_limit=50)
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: datetime(2026, 12, 20, 16, 0, 0, tzinfo=timezone.utc))

    # 1. Exact Codex repro: Reserve model A under pool_1 -> reassign A to pool_2 -> mark_dispatched(A) MUST cancel & reject!
    res_a = ledger.reserve_for_model(model_id="gemini-2.5-flash", operation="vision_description", requires_vision=True, estimated_input_tokens=50)
    assert res_a["quota_pool_id"] == "gemini:pool_1"

    _seed_verified_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_2", supports_vision=True, rpm_limit=5)
    with pytest.raises(QuotaRejectedError) as exc_pool:
        ledger.mark_dispatched(res_a["reservation_id"])
    assert exc_pool.value.reason == "quota_pool_reassigned"
    a_after = ledger.get_reservation(res_a["reservation_id"])
    assert a_after["state"] == RESERVATION_STATE_CANCELLED
    assert a_after["counted_against_quota"] is False

    # Model B under pool_2 (RPM=1) reserves and dispatches cleanly, and re-reserving A under pool_2 is now blocked at 1/1 RPM!
    res_b = ledger.reserve_for_model(model_id="gemini-2.5-pro", estimated_input_tokens=50)
    res_b = ledger.mark_dispatched(res_b["reservation_id"])
    assert res_b["state"] == RESERVATION_STATE_DISPATCHED
    with pytest.raises(QuotaRejectedError) as exc_p2_full:
        ledger.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=50)
    assert exc_p2_full.value.reason == "rpm_limit_exceeded"

    # 2. Catalog capability changes between reservation & dispatch cancel and block dispatch
    _seed_verified_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_1", supports_vision=True, supports_structured_json=True, rpm_limit=10)
    res_vis = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        requires_vision=True,
        requires_json=True,
        estimated_input_tokens=50,
    )
    # Flip supports_vision -> False before dispatch
    _seed_verified_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_1", supports_vision=False, supports_structured_json=True, rpm_limit=10)
    with pytest.raises(QuotaRejectedError) as exc_cap_vis:
        ledger.mark_dispatched(res_vis["reservation_id"])
    assert exc_cap_vis.value.reason == "missing_vision_capability"
    assert ledger.get_reservation(res_vis["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # Flip supports_structured_json -> False before dispatch
    _seed_verified_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_1", supports_vision=True, supports_structured_json=True, rpm_limit=10)
    res_json = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        requires_vision=False,
        requires_json=True,
        estimated_input_tokens=50,
    )
    _seed_verified_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_1", supports_vision=True, supports_structured_json=False, rpm_limit=10)
    with pytest.raises(QuotaRejectedError) as exc_cap_json:
        ledger.mark_dispatched(res_json["reservation_id"])
    assert exc_cap_json.value.reason == "missing_json_capability"
    assert ledger.get_reservation(res_json["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # Unverify model before dispatch
    _seed_verified_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_1", supports_vision=True, supports_structured_json=True, rpm_limit=10)
    res_unv = ledger.reserve_for_model(model_id="gemini-2.5-flash", operation="reconciliation", estimated_input_tokens=50)
    with db.connect() as conn:
        conn.execute("UPDATE model_catalog SET verified = 0 WHERE model_id = 'gemini-2.5-flash'")
    with pytest.raises(QuotaRejectedError) as exc_unv:
        ledger.mark_dispatched(res_unv["reservation_id"])
    assert exc_unv.value.reason == "model_unverified"
    assert ledger.get_reservation(res_unv["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED


def test_automatic_revision_binding_and_missing_post_rejection(tmp_path: Path):
    db_file = tmp_path / "auto_rev.db"
    db = Database(db_file)
    db.init_schema()
    _seed_verified_model(db, "gemini-2.5-flash", rpm_limit=10, rpd_limit=50)

    post_a, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/AUTOREV_A/", caption="Initial caption"))
    post_dep, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/AUTOREV_DEP/", caption="Related initial"))
    settings = Settings(db_path=str(db_file), gemini_rpd_limit=50)
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: datetime(2026, 12, 20, 17, 0, 0, tzinfo=timezone.utc))

    # 1. Exact Codex repro: Reserve for post A using post_id ONLY (no explicit expected revisions)
    r_auto = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        estimated_input_tokens=80,
    )
    assert r_auto["bound_expected_privacy_revision"] == 1
    assert r_auto["bound_expected_evidence_revision"] == 1

    # Recapture A with materially changed caption -> evidence_revision becomes 2
    db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/AUTOREV_A/", caption="Updated materially different caption"))
    assert db.get_post(post_a["id"])["evidence_revision"] == 2

    # mark_dispatched MUST fail closed with StaleEvidenceMidRunError and cancel!
    with pytest.raises(StaleEvidenceMidRunError):
        ledger.mark_dispatched(r_auto["reservation_id"])
    assert ledger.get_reservation(r_auto["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # 2. Same automatic revision snapshotting for related-post dependencies passed via similar_post_ids only!
    r_dep_auto = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        similar_post_ids=[post_dep["id"]],
        estimated_input_tokens=80,
    )
    assert r_dep_auto["bound_similar_dependencies"] == [
        {"post_id": post_dep["id"], "privacy_revision": 1, "evidence_revision": 1}
    ]
    db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/AUTOREV_DEP/", caption="Related post changed caption"))
    with pytest.raises(DependencyPrivacyRevokedError):
        ledger.mark_dispatched(r_dep_auto["reservation_id"])
    assert ledger.get_reservation(r_dep_auto["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # 3. Missing post record or revision binding without post_id MUST fail closed
    with pytest.raises(StaleEvidenceMidRunError):
        ledger.reserve_for_model(model_id="gemini-2.5-flash", post_id="nonexistent-post-id")
    with pytest.raises(StaleEvidenceMidRunError):
        ledger.reserve_for_model(model_id="gemini-2.5-flash", post_id=None, expected_evidence_revision=1)
    with pytest.raises(StaleEvidenceMidRunError):
        ledger.reserve_for_model(model_id="gemini-2.5-flash", post_id=None, require_post_record=True)

    lease_a = db.acquire_direct_job_lease(post_a["id"], worker_id="w-post", lease_seconds=60)
    with pytest.raises(StaleLeaseError):
        ledger.reserve_for_model(model_id="gemini-2.5-flash", post_id=None, job_lease=lease_a)

    # 4. Legitimate non-post operation still works cleanly
    r_nonpost = ledger.reserve_for_model(model_id="gemini-2.5-flash", operation="llm_call", estimated_input_tokens=40)
    r_nonpost = ledger.mark_dispatched(r_nonpost["reservation_id"])
    assert r_nonpost["state"] == RESERVATION_STATE_DISPATCHED


def test_legacy_migration6_and_migration7_upgrades_and_incomplete_reservation_blocking(tmp_path: Path):
    now_iso = "2026-12-20T12:00:00+00:00"
    exp_iso = "2026-12-20T12:10:00+00:00"

    # =========================================================================
    # Part A: Genuine Migration 6 SQLite schema & data fixture (matching 4375e50)
    # =========================================================================
    mig6_file = tmp_path / "genuine_mig6.db"
    db_prep = Database(mig6_file)
    db_prep.init_schema()
    p1, _ = db_prep.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/MIG6_POST/", caption="Legacy Mig6 post"))

    with db_prep.connect() as conn:
        # Downgrade quota_reservations, quota_pools & model_catalog literally to Migration 6 structure (4375e50)
        conn.execute("DROP TABLE IF EXISTS quota_pools")
        conn.execute("DROP TABLE IF EXISTS quota_reservations")
        conn.execute("DROP TABLE IF EXISTS model_catalog")
        conn.execute("DELETE FROM schema_migrations WHERE version >= 6")
        conn.execute(
            """
            CREATE TABLE model_catalog (
                model_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT 'gemini',
                supports_text INTEGER NOT NULL DEFAULT 1,
                supports_vision INTEGER NOT NULL DEFAULT 0,
                supports_structured_json INTEGER NOT NULL DEFAULT 1,
                supported_operations_json TEXT NOT NULL DEFAULT '[]',
                context_token_limit INTEGER,
                output_token_limit INTEGER,
                free_tier_eligible INTEGER NOT NULL DEFAULT 0,
                is_paid_only INTEGER NOT NULL DEFAULT 0,
                enabled INTEGER NOT NULL DEFAULT 1,
                verified INTEGER NOT NULL DEFAULT 0,
                quota_pool_id TEXT NOT NULL DEFAULT 'gemini:default_project_pool',
                rpm_limit INTEGER,
                tpm_limit INTEGER,
                rpd_limit INTEGER,
                priority_tier INTEGER NOT NULL DEFAULT 100,
                config_source TEXT NOT NULL DEFAULT 'builtin_conservative',
                verified_at TEXT,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE quota_reservations (
                reservation_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE,
                provider TEXT NOT NULL,
                model_id TEXT NOT NULL,
                quota_pool_id TEXT NOT NULL,
                project_scope TEXT NOT NULL DEFAULT 'default',
                operation TEXT NOT NULL DEFAULT 'llm_call',
                post_id TEXT,
                job_id INTEGER,
                claim_token TEXT,
                claim_generation INTEGER,
                state TEXT NOT NULL,
                requests_reserved INTEGER NOT NULL DEFAULT 1,
                estimated_input_tokens INTEGER NOT NULL DEFAULT 0,
                actual_input_tokens INTEGER,
                actual_output_tokens INTEGER,
                actual_total_tokens INTEGER,
                quota_day_key TEXT NOT NULL,
                month_key TEXT NOT NULL,
                counted_against_quota INTEGER NOT NULL DEFAULT 1,
                usage_ledger_recorded INTEGER NOT NULL DEFAULT 0,
                provider_event_recorded INTEGER NOT NULL DEFAULT 0,
                error_category TEXT,
                http_status INTEGER,
                retry_after_seconds REAL,
                reserved_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                dispatched_at TEXT,
                settled_at TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        # Seed Migration 6 builtin_catalog rows: one customized with rpm_limit=12 ONLY, one untouched, one explicit user_verified
        conn.execute(
            """
            INSERT INTO model_catalog (
                model_id, display_name, provider, supports_text, supports_vision, supports_structured_json,
                supported_operations_json, context_token_limit, output_token_limit,
                free_tier_eligible, is_paid_only, enabled, verified, quota_pool_id,
                rpm_limit, tpm_limit, rpd_limit, priority_tier, config_source, verified_at, notes, created_at, updated_at
            ) VALUES
            ('gemini-2.5-flash', 'Gemini 2.5 Flash', 'gemini', 1, 1, 1, '["llm_call","vision_description","reconciliation","factcheck_evaluation"]', 1048576, 65536, 1, 0, 1, 1, 'gemini:default_project_pool', 12, NULL, NULL, 20, 'builtin_catalog', '2026-12-19T00:00:00+00:00', 'Builtin seed with user rpm', ?, ?),
            ('gemini-2.5-flash-lite', 'Gemini 2.5 Flash-Lite', 'gemini', 1, 1, 1, '["llm_call","vision_description","reconciliation","factcheck_evaluation"]', 1048576, 65536, 1, 0, 1, 1, 'gemini:default_project_pool', NULL, NULL, NULL, 10, 'builtin_catalog', '2026-12-19T00:00:00+00:00', 'Untouched builtin seed', ?, ?),
            ('gemini-2.5-pro', 'Gemini 2.5 Pro', 'gemini', 1, 1, 1, '["llm_call","vision_description","reconciliation","factcheck_evaluation"]', 1048576, 65536, 1, 0, 1, 1, 'gemini:default_project_pool', 20, 40000, 100, 30, 'user_verified', '2026-12-20T01:00:00+00:00', 'Explicit user verification', ?, ?)
            """,
            (now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
        )
        # Seed Migration 6 quota_reservations: reserved vision_description, dispatched, unknown_outcome
        conn.execute(
            """
            INSERT INTO quota_reservations (
                reservation_id, idempotency_key, provider, model_id, quota_pool_id,
                project_scope, operation, post_id, state, requests_reserved,
                estimated_input_tokens, quota_day_key, month_key, counted_against_quota,
                usage_ledger_recorded, provider_event_recorded, reserved_at, expires_at, updated_at
            ) VALUES
            ('m6-res-vis', 'm6-k1', 'gemini', 'gemini-2.5-pro', 'gemini:default_project_pool', 'default', 'vision_description', ?, 'reserved', 1, 100, '2026-12-20', '2026-12', 1, 0, 0, ?, ?, ?),
            ('m6-disp', 'm6-k2', 'gemini', 'gemini-2.5-pro', 'gemini:default_project_pool', 'default', 'reconciliation', ?, 'dispatched', 1, 150, '2026-12-20', '2026-12', 1, 0, 0, ?, ?, ?),
            ('m6-unk', 'm6-k3', 'gemini', 'gemini-2.5-pro', 'gemini:default_project_pool', 'default', 'vision_description', ?, 'unknown_outcome', 1, 200, '2026-12-20', '2026-12', 1, 0, 0, ?, ?, ?)
            """,
            (p1["id"], now_iso, exp_iso, now_iso, p1["id"], now_iso, exp_iso, now_iso, p1["id"], now_iso, exp_iso, now_iso),
        )
        conn.execute(
            "INSERT INTO usage_ledger (day_key, month_key, action_type, provider, model, tokens_used, requests_count, post_id, created_at) VALUES ('2026-12-20', '2026-12', 'llm_call', 'gemini', 'gemini-2.5-flash', 321, 1, ?, ?)",
            (p1["id"], now_iso),
        )
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (6, 'phase2b2_model_catalog_and_quota_ledger', ?)",
            (now_iso,),
        )

    # Upgrade genuine Migration 6 DB -> current (run init_schema TWICE for idempotency)
    upgraded_m6 = Database(mig6_file)
    upgraded_m6.init_schema()
    upgraded_m6.init_schema()

    with upgraded_m6.connect() as conn:
        assert conn.execute("PRAGMA quick_check").fetchall()[0][0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        migs = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
        assert migs == [1, 2, 3, 4, 5, 6, 7, 8, 9]
        # Existing usage_ledger row preserved
        assert conn.execute("SELECT COUNT(*), COALESCE(SUM(tokens_used), 0) FROM usage_ledger").fetchone()[:] == (1, 321)

    flash_m6 = upgraded_m6.get_model_catalog_entry("gemini-2.5-flash")
    assert flash_m6["rpm_limit"] == 12  # Customized limit preserved!
    assert flash_m6["verified"] is False
    assert flash_m6["free_tier_eligible"] is False
    assert flash_m6["verified_at"] is None
    assert flash_m6["config_source"] == "builtin_metadata"

    lite_m6 = upgraded_m6.get_model_catalog_entry("gemini-2.5-flash-lite")
    assert lite_m6["verified"] is False
    assert lite_m6["free_tier_eligible"] is False
    assert lite_m6["verified_at"] is None

    pro_m6 = upgraded_m6.get_model_catalog_entry("gemini-2.5-pro")
    assert pro_m6["verified"] is True
    assert pro_m6["free_tier_eligible"] is True
    assert pro_m6["verified_at"] == "2026-12-20T01:00:00+00:00"
    assert pro_m6["rpm_limit"] == 20

    # Customized limits WITHOUT verification MUST NOT permit reservation!
    s_m6 = Settings(db_path=str(mig6_file), gemini_rpd_limit=100)
    l_m6 = TransactionalQuotaLedger(upgraded_m6, s_m6)
    with pytest.raises(QuotaRejectedError) as exc_unver:
        l_m6.reserve_for_model(model_id="gemini-2.5-flash", estimated_input_tokens=20)
    assert exc_unver.value.reason == "model_unverified"

    res_vis = l_m6.get_reservation("m6-res-vis")
    assert res_vis["bound_operation"] == "vision_description"
    assert res_vis["state"] == RESERVATION_STATE_CANCELLED
    assert res_vis["counted_against_quota"] is False
    assert res_vis["error_category"] == "legacy_reservation_cancelled_missing_context"

    res_disp = l_m6.get_reservation("m6-disp")
    assert res_disp["state"] == RESERVATION_STATE_DISPATCHED
    assert res_disp["counted_against_quota"] is True
    assert res_disp["bound_operation"] == "reconciliation"

    res_unk = l_m6.get_reservation("m6-unk")
    assert res_unk["state"] == RESERVATION_STATE_UNKNOWN_OUTCOME
    assert res_unk["counted_against_quota"] is True
    assert res_unk["bound_operation"] == "vision_description"

    # =========================================================================
    # Part B: Existing Migration 7 corrective upgrade (matching 2e1087c defects)
    # =========================================================================
    mig7_file = tmp_path / "existing_mig7.db"
    db_m7 = Database(mig7_file)
    db_m7.init_schema()
    p7, _ = db_m7.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/MIG7_POST/", caption="Mig7 post"))
    with db_m7.connect() as conn:
        # Simulate commit 2e1087c Mig 7 row state: version=8 absent, broken bound_operation='llm_call', empty bound_context_hash,
        # and builtin_catalog with custom rpm_limit=15 that retained fabricated verification
        conn.execute("DELETE FROM schema_migrations WHERE version >= 8")
        conn.execute(
            """
            UPDATE model_catalog
            SET verified = 1, free_tier_eligible = 1, verified_at = '2026-12-19T00:00:00+00:00',
                config_source = 'builtin_catalog', rpm_limit = 15
            WHERE model_id = 'gemini-2.5-flash'
            """
        )
        conn.execute(
            """
            INSERT INTO quota_reservations (
                reservation_id, provider, model_id, quota_pool_id,
                project_scope, operation, post_id, state, requests_reserved,
                estimated_input_tokens, quota_day_key, month_key, counted_against_quota,
                bound_post_id, bound_operation, bound_model_id,
                bound_provider, bound_quota_pool_id, bound_context_hash,
                reserved_at, expires_at, updated_at
            ) VALUES (
                'm7-broken-op', 'gemini', 'gemini-2.5-flash', 'gemini:default_project_pool',
                'default', 'vision_description', ?, 'reserved', 1,
                100, '2026-12-20', '2026-12', 1,
                ?, 'llm_call', 'gemini-2.5-flash',
                '', '', '',
                ?, ?, ?
            )
            """,
            (p7["id"], p7["id"], now_iso, exp_iso, now_iso),
        )

    db_m7_up = Database(mig7_file)
    db_m7_up.init_schema()
    db_m7_up.init_schema()

    flash_m7 = db_m7_up.get_model_catalog_entry("gemini-2.5-flash")
    assert flash_m7["rpm_limit"] == 15
    assert flash_m7["verified"] is False
    assert flash_m7["free_tier_eligible"] is False
    assert flash_m7["verified_at"] is None
    assert flash_m7["config_source"] == "builtin_metadata"

    s_m7 = Settings(db_path=str(mig7_file), gemini_rpd_limit=100)
    l_m7 = TransactionalQuotaLedger(db_m7_up, s_m7)
    r_m7 = l_m7.get_reservation("m7-broken-op")
    assert r_m7["bound_operation"] == "vision_description"
    assert r_m7["bound_provider"] == "gemini"
    assert r_m7["bound_quota_pool_id"] == "gemini:default_project_pool"
    assert r_m7["state"] == RESERVATION_STATE_CANCELLED
    assert r_m7["counted_against_quota"] is False

    # Even if an incomplete row somehow exists in 'reserved' at runtime, mark_dispatched cancels & blocks it!
    _seed_verified_model(db_m7_up, "gemini-2.5-pro", rpm_limit=10, rpd_limit=50)
    with db_m7_up.connect() as conn:
        conn.execute(
            """
            INSERT INTO quota_reservations (
                reservation_id, provider, model_id, quota_pool_id,
                project_scope, operation, post_id, state, requests_reserved,
                estimated_input_tokens, quota_day_key, month_key, counted_against_quota,
                bound_post_id, bound_operation, bound_model_id,
                bound_provider, bound_quota_pool_id, bound_context_hash,
                reserved_at, expires_at, updated_at
            ) VALUES (
                'manual-incomplete', 'gemini', 'gemini-2.5-pro', 'gemini:default_project_pool',
                'default', 'reconciliation', ?, 'reserved', 1,
                50, '2026-12-20', '2026-12', 1,
                ?, 'reconciliation', 'gemini-2.5-pro',
                'gemini', 'gemini:default_project_pool', '',
                ?, '2099-01-01T00:00:00+00:00', ?
            )
            """,
            (p7["id"], p7["id"], now_iso, now_iso),
        )
    with pytest.raises(QuotaRejectedError) as exc_inc:
        l_m7.mark_dispatched("manual-incomplete")
    assert exc_inc.value.reason == "incomplete_bound_authorization_context"
    assert l_m7.get_reservation("manual-incomplete")["state"] == RESERVATION_STATE_CANCELLED
