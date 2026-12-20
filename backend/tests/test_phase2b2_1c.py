from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Callable

import pytest

from app.config import Settings
from app.containment import AnalysisDispatchBlockedError
from app.db import Database, StaleLeaseError
from app.models import PostCaptureRequest
from app.privacy import DependencyPrivacyRevokedError, PrivacyRevokedMidRunError
from app.providers.model_catalog import DEFAULT_GEMINI_QUOTA_POOL_ID, ModelCatalogEntry
from app.providers.quota_ledger import (
    RESERVATION_STATE_CANCELLED,
    RESERVATION_STATE_DISPATCHED,
    QuotaRejectedError,
    TransactionalQuotaLedger,
)


def _seed_model(db: Database, *, rpm_limit: int = 1, rpd_limit: int = 20) -> None:
    db.upsert_model_catalog_entry(
        ModelCatalogEntry(
            model_id="gemini-2.5-flash",
            display_name="Gemini 2.5 Flash",
            provider="gemini",
            supports_text=True,
            supports_vision=True,
            supports_structured_json=True,
            context_token_limit=1_048_576,
            output_token_limit=65_536,
            free_tier_eligible=True,
            verified=True,
            quota_pool_id=DEFAULT_GEMINI_QUOTA_POOL_ID,
            rpm_limit=rpm_limit,
            tpm_limit=50_000,
            rpd_limit=rpd_limit,
            priority_tier=10,
            config_source="user_verified",
            verified_at="2026-12-20T00:00:00+00:00",
        ).to_db_dict()
    )


def _run_with_tx_barrier(
    db_file: Path,
    ledger: TransactionalQuotaLedger,
    dispatch_fn: Callable[[], dict[str, Any]],
    mutate_under_lock: Callable[[sqlite3.Connection], None],
) -> tuple[dict[str, Any] | None, BaseException | None]:
    """
    Deterministically runs `dispatch_fn()` through its REAL `_enforce_guards()` check,
    pauses it immediately before `BEGIN IMMEDIATE`, acquires a competing SQLite write
    lock on a second connection, executes `mutate_under_lock`, releases `dispatch_fn()`
    so it waits on the real SQLite write lock, commits the mutation, and returns
    `(result, exception)`.
    """
    guards_passed = threading.Event()
    release_dispatch = threading.Event()
    outcome: dict[str, Any] = {"result": None, "exc": None}

    orig_enforce = ledger._enforce_guards

    def _wrapped_enforce(*args: Any, **kwargs: Any) -> Any:
        out = orig_enforce(*args, **kwargs)
        guards_passed.set()
        assert release_dispatch.wait(timeout=5.0), "Barrier timed out waiting to release dispatch thread"
        return out

    ledger._enforce_guards = _wrapped_enforce  # type: ignore[method-assign]

    def _worker() -> None:
        try:
            outcome["result"] = dispatch_fn()
        except BaseException as exc:
            outcome["exc"] = exc

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    try:
        assert guards_passed.wait(timeout=5.0), "Dispatch thread did not complete _enforce_guards()"
        writer_conn = sqlite3.connect(str(db_file), timeout=10.0, isolation_level=None)
        try:
            writer_conn.execute("BEGIN IMMEDIATE")
            mutate_under_lock(writer_conn)
            release_dispatch.set()
            # Ensure worker thread hits the real SQLite write lock before commit
            time.sleep(0.08)
            writer_conn.execute("COMMIT")
        finally:
            writer_conn.close()
        t.join(timeout=10.0)
        assert not t.is_alive(), "Dispatch thread hung after SQLite write lock released"
    finally:
        ledger._enforce_guards = orig_enforce  # type: ignore[method-assign]
        release_dispatch.set()

    return outcome["result"], outcome["exc"]


def test_two_connection_contention_related_and_primary_post_revocations(tmp_path: Path):
    db_file = tmp_path / "contention_deps.db"
    db = Database(db_file)
    db.init_schema()
    _seed_model(db, rpm_limit=1, rpd_limit=20)

    settings = Settings(db_path=str(db_file), gemini_rpd_limit=20)
    clock_state = {"now": datetime(2026, 12, 20, 18, 0, 0, tzinfo=timezone.utc)}
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: clock_state["now"])

    # 1. Exact Codex repro: Related post B becomes private while mark_dispatched waits for final TX
    post_a, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/C1C_A/", caption="Primary A"))
    post_b, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/C1C_B/", caption="Related B"))
    res_b_priv = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        similar_post_dependencies=[{"post_id": post_b["id"], "privacy_revision": 1, "evidence_revision": 1}],
        estimated_input_tokens=50,
    )

    result, exc = _run_with_tx_barrier(
        db_file,
        ledger,
        lambda: ledger.mark_dispatched(res_b_priv["reservation_id"]),
        lambda wc: wc.execute(
            "UPDATE posts SET privacy_is_private = 1, privacy_revision = privacy_revision + 1 WHERE id = ?",
            (post_b["id"],),
        ),
    )
    assert result is None
    assert isinstance(exc, DependencyPrivacyRevokedError)
    assert exc.reason == "similar_post_privacy_changed" or exc.reason == "similar_post_restricted"
    row_after = ledger.get_reservation(res_b_priv["reservation_id"])
    assert row_after["state"] == RESERVATION_STATE_CANCELLED
    assert row_after["counted_against_quota"] is False

    # Capacity was released (RPM=1 allows a fresh reservation immediately!)
    res_after_rel = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        estimated_input_tokens=50,
    )
    ledger.cancel_reservation(res_after_rel["reservation_id"])

    # 2. Related post C evidence changes during lock wait -> blocked & cancelled
    post_c, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/C1C_C/", caption="Related C"))
    res_c_ev = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        similar_post_dependencies=[{"post_id": post_c["id"], "privacy_revision": 1, "evidence_revision": 1}],
        estimated_input_tokens=50,
    )
    result, exc = _run_with_tx_barrier(
        db_file,
        ledger,
        lambda: ledger.mark_dispatched(res_c_ev["reservation_id"]),
        lambda wc: wc.execute(
            "UPDATE posts SET caption = 'Changed C', evidence_revision = evidence_revision + 1 WHERE id = ?",
            (post_c["id"],),
        ),
    )
    assert result is None
    assert isinstance(exc, DependencyPrivacyRevokedError)
    assert exc.reason == "similar_post_evidence_changed"
    assert ledger.get_reservation(res_c_ev["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED
    assert ledger.get_reservation(res_c_ev["reservation_id"])["counted_against_quota"] is False

    # 3. Related post D disappears during lock wait -> blocked & cancelled
    post_d, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/C1C_D/", caption="Related D"))
    res_d_del = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        similar_post_ids=[post_d["id"]],
        estimated_input_tokens=50,
    )
    result, exc = _run_with_tx_barrier(
        db_file,
        ledger,
        lambda: ledger.mark_dispatched(res_d_del["reservation_id"]),
        lambda wc: wc.execute("DELETE FROM posts WHERE id = ?", (post_d["id"],)),
    )
    assert result is None
    assert isinstance(exc, DependencyPrivacyRevokedError)
    assert exc.reason == "similar_post_missing"
    assert ledger.get_reservation(res_d_del["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED

    # 4. Primary post A privacy change control -> blocked & cancelled
    res_a_priv = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_a["id"],
        estimated_input_tokens=50,
    )
    result, exc = _run_with_tx_barrier(
        db_file,
        ledger,
        lambda: ledger.mark_dispatched(res_a_priv["reservation_id"]),
        lambda wc: wc.execute(
            "UPDATE posts SET privacy_is_private = 1, privacy_revision = privacy_revision + 1 WHERE id = ?",
            (post_a["id"],),
        ),
    )
    assert result is None
    assert isinstance(exc, PrivacyRevokedMidRunError)
    assert ledger.get_reservation(res_a_priv["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED
    assert ledger.get_reservation(res_a_priv["reservation_id"])["counted_against_quota"] is False


def test_two_connection_contention_lease_pause_expiry_and_unchanged_dispatch(tmp_path: Path):
    db_file = tmp_path / "contention_guards.db"
    db = Database(db_file)
    db.init_schema()
    _seed_model(db, rpm_limit=2, rpd_limit=20)

    settings = Settings(db_path=str(db_file), gemini_rpd_limit=20)
    clock_state = {"now": datetime(2026, 12, 20, 19, 0, 0, tzinfo=timezone.utc)}
    ledger = TransactionalQuotaLedger(db, settings, clock=lambda: clock_state["now"])

    post_p, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/C1C_P/", caption="Primary P"))
    post_r, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/C1C_R/", caption="Related R"))

    # Keep one already-dispatched reservation to verify its accounting stays untouched throughout
    res_existing = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_p["id"],
        estimated_input_tokens=40,
    )
    res_existing = ledger.mark_dispatched(res_existing["reservation_id"])
    assert res_existing["state"] == RESERVATION_STATE_DISPATCHED

    # 1. Lease ownership changes while waiting for final TX -> StaleLeaseError & cancelled
    lease1 = db.acquire_direct_job_lease(post_p["id"], worker_id="w1", lease_seconds=60)
    res_lease = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_p["id"],
        job_lease=lease1,
        estimated_input_tokens=50,
    )
    result, exc = _run_with_tx_barrier(
        db_file,
        ledger,
        lambda: ledger.mark_dispatched(res_lease["reservation_id"]),
        lambda wc: wc.execute(
            "UPDATE analysis_jobs SET claim_token = 'stolen-token', claim_generation = claim_generation + 1 WHERE id = ?",
            (lease1.job_id,),
        ),
    )
    assert result is None
    assert isinstance(exc, StaleLeaseError)
    assert ledger.get_reservation(res_lease["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED
    assert ledger.get_reservation(res_lease["reservation_id"])["counted_against_quota"] is False

    # 2. Manual pause becomes active while waiting for final TX -> AnalysisDispatchBlockedError & cancelled
    res_pause = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_p["id"],
        estimated_input_tokens=50,
    )
    result, exc = _run_with_tx_barrier(
        db_file,
        ledger,
        lambda: ledger.mark_dispatched(res_pause["reservation_id"]),
        lambda wc: wc.execute(
            "INSERT INTO worker_control_state (id, analysis_paused, pause_reason, paused_at, updated_at) "
            "VALUES (1, 1, 'Paused mid-wait', '2026-12-20T19:00:00+00:00', '2026-12-20T19:00:00+00:00') "
            "ON CONFLICT(id) DO UPDATE SET analysis_paused = 1, pause_reason = 'Paused mid-wait'"
        ),
    )
    assert result is None
    assert isinstance(exc, AnalysisDispatchBlockedError)
    assert exc.state == "manually_paused"
    assert ledger.get_reservation(res_pause["reservation_id"])["state"] == RESERVATION_STATE_CANCELLED
    assert ledger.get_reservation(res_pause["reservation_id"])["counted_against_quota"] is False
    db.set_analysis_paused(False)

    # 3. Reservation expires while waiting for final TX -> clock refreshed post-lock cancels & rejects
    res_exp = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_p["id"],
        estimated_input_tokens=50,
        ttl_seconds=10.0,
    )

    def _advance_clock(_wc: sqlite3.Connection) -> None:
        clock_state["now"] = clock_state["now"] + timedelta(seconds=15)

    result, exc = _run_with_tx_barrier(
        db_file,
        ledger,
        lambda: ledger.mark_dispatched(res_exp["reservation_id"]),
        _advance_clock,
    )
    assert result is None
    assert isinstance(exc, QuotaRejectedError)
    assert exc.reason == "invalid_state_cancelled"
    exp_row = ledger.get_reservation(res_exp["reservation_id"])
    assert exp_row["state"] == RESERVATION_STATE_CANCELLED
    assert exp_row["counted_against_quota"] is False
    assert exp_row["error_category"] == "reservation_expired_undispatched"

    # 4. Unchanged valid authorization still dispatches ONCE even under write-lock contention
    res_ok = ledger.reserve_for_model(
        model_id="gemini-2.5-flash",
        operation="reconciliation",
        post_id=post_p["id"],
        similar_post_dependencies=[{"post_id": post_r["id"], "privacy_revision": 1, "evidence_revision": 1}],
        estimated_input_tokens=50,
    )
    result, exc = _run_with_tx_barrier(
        db_file,
        ledger,
        lambda: ledger.mark_dispatched(res_ok["reservation_id"]),
        lambda wc: wc.execute("SELECT 1"),
    )
    assert exc is None
    assert result is not None
    assert result["state"] == RESERVATION_STATE_DISPATCHED
    # Duplicate dispatch still rejected cleanly
    with pytest.raises(QuotaRejectedError) as exc_dup:
        ledger.mark_dispatched(res_ok["reservation_id"])
    assert exc_dup.value.reason == f"invalid_state_{RESERVATION_STATE_DISPATCHED}"

    # Existing dispatched reservation + res_ok remain accounted for (2/2 RPM, zero leak from cancelled rows)
    assert ledger.get_reservation(res_existing["reservation_id"])["state"] == RESERVATION_STATE_DISPATCHED
    assert ledger.get_reservation(res_existing["reservation_id"])["counted_against_quota"] is True
    snap = ledger.get_usage_snapshot(model_id="gemini-2.5-flash")
    assert snap["model_rpm"] == 2
