"""Transactional SQLite quota ledger, DST-safe reset windows, reservations, and cooldown primitives."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
import sqlite3
from typing import Any, Callable, Sequence
import uuid
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.config import Settings
from app.containment import evaluate_analysis_dispatch, AnalysisDispatchBlockedError
from app.db import Database, StaleLeaseError
from app.privacy import ensure_outbound_dispatch_authorized
from app.providers.base import (
    BudgetExceededError,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
    sanitize_error_message,
)
from app.providers.model_catalog import (
    DEFAULT_GEMINI_QUOTA_POOL_ID,
    ModelCatalogEntry,
    is_model_eligible,
    load_configured_model_catalog,
    rank_eligible_candidates,
)

RESERVATION_STATE_RESERVED = "reserved"
RESERVATION_STATE_DISPATCHED = "dispatched"
RESERVATION_STATE_SETTLED = "settled"
RESERVATION_STATE_FAILED = "failed"
RESERVATION_STATE_CANCELLED = "cancelled"
RESERVATION_STATE_UNKNOWN_OUTCOME = "unknown_outcome"

VALID_RESERVATION_STATES = frozenset(
    {
        RESERVATION_STATE_RESERVED,
        RESERVATION_STATE_DISPATCHED,
        RESERVATION_STATE_SETTLED,
        RESERVATION_STATE_FAILED,
        RESERVATION_STATE_CANCELLED,
        RESERVATION_STATE_UNKNOWN_OUTCOME,
    }
)


def _nth_sunday_of_month(year: int, month: int, nth: int) -> datetime:
    first = datetime(year, month, 1)
    # weekday(): Monday=0 .. Sunday=6
    offset = (6 - first.weekday()) % 7
    day = 1 + offset + 7 * (nth - 1)
    return datetime(year, month, day)


class _USPacificTimeZone(tzinfo):
    """
    Pure-stdlib DST-aware America/Los_Angeles tzinfo (2007+ US rules: 2nd Sunday in
    March 02:00 -> 1st Sunday in November 02:00) for Windows environments lacking tzdata.
    """

    def _dst_bounds_local(self, year: int) -> tuple[datetime, datetime]:
        start = _nth_sunday_of_month(year, 3, 2).replace(hour=2)
        end = _nth_sunday_of_month(year, 11, 1).replace(hour=2)
        return start, end

    def dst(self, dt: datetime | None) -> timedelta:
        if dt is None:
            return timedelta(0)
        naive = dt.replace(tzinfo=None)
        start, end = self._dst_bounds_local(naive.year)
        # In the 1-hour fall-back fold [01:00, 02:00), fold=0 is PDT (+1h) and fold=1 is PST (0h)
        if start <= naive < end - timedelta(hours=1):
            return timedelta(hours=1)
        if end - timedelta(hours=1) <= naive < end:
            return timedelta(0) if getattr(dt, "fold", 0) == 1 else timedelta(hours=1)
        return timedelta(0)

    def utcoffset(self, dt: datetime | None) -> timedelta:
        return timedelta(hours=-8) + self.dst(dt)

    def tzname(self, dt: datetime | None) -> str:
        return "PDT" if self.dst(dt) != timedelta(0) else "PST"

    def fromutc(self, dt: datetime) -> datetime:
        naive_utc = dt.replace(tzinfo=None)
        year = naive_utc.year
        # Transition instants in UTC:
        # Spring forward: 02:00 PST == 10:00 UTC
        # Fall back: 02:00 PDT == 09:00 UTC (ambiguous local 01:00..02:00 -> 08:00..09:00 is fold=0, 09:00..10:00 is fold=1)
        start_local, end_local = self._dst_bounds_local(year)
        spring_utc = start_local + timedelta(hours=8)
        fall_utc = end_local + timedelta(hours=7)
        if spring_utc <= naive_utc < fall_utc:
            local_naive = naive_utc - timedelta(hours=7)
            return local_naive.replace(tzinfo=self, fold=0)
        local_naive = naive_utc - timedelta(hours=8)
        in_fold = (fall_utc <= naive_utc < fall_utc + timedelta(hours=1))
        return local_naive.replace(tzinfo=self, fold=1 if in_fold else 0)


_PACIFIC_FALLBACK_TZ = _USPacificTimeZone()


def resolve_quota_timezone(tz_name: str = "America/Los_Angeles") -> tzinfo:
    """
    Resolves configured quota reset timezone with DST-safe US/Pacific fallback on Windows
    when system tzdata is unavailable.
    """
    clean = (tz_name or "America/Los_Angeles").strip()
    if clean.upper() in ("UTC", "Z", "ETC/UTC"):
        return timezone.utc
    try:
        return ZoneInfo(clean)
    except ZoneInfoNotFoundError:
        if clean in ("America/Los_Angeles", "US/Pacific", "America/Pacific", "PST8PDT"):
            return _PACIFIC_FALLBACK_TZ
        raise


def compute_quota_day_window(
    now_utc: datetime,
    tz_name: str = "America/Los_Angeles",
) -> tuple[str, datetime, datetime]:
    """
    Computes `(quota_day_key, day_start_utc, next_reset_utc)` in the configured timezone,
    handling 23-hour spring-forward and 25-hour fall-back DST transitions accurately.
    """
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)

    tz = resolve_quota_timezone(tz_name)
    local_now = now_utc.astimezone(tz)
    local_date = local_now.date()
    next_local_date = local_date + timedelta(days=1)

    day_start_local = datetime(local_date.year, local_date.month, local_date.day, 0, 0, 0, tzinfo=tz)
    next_reset_local = datetime(next_local_date.year, next_local_date.month, next_local_date.day, 0, 0, 0, tzinfo=tz)
    return (
        local_date.isoformat(),
        day_start_local.astimezone(timezone.utc),
        next_reset_local.astimezone(timezone.utc),
    )


class QuotaRejectedError(RateLimitError):
    """Raised when quota reservation or state transition rejects dispatch cleanly without bypassing guards."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        retry_after: float = 60.0,
        error_category: str = "quota_exhausted",
        requires_manual_action: bool = False,
        model_id: str | None = None,
        quota_pool_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            retry_after=retry_after,
            status_code=429,
            error_category=error_category,
            requires_manual_action=requires_manual_action,
            quota_metric=reason,
        )
        self.reason = reason
        self.model_id = model_id
        self.quota_pool_id = quota_pool_id


def _ensure_utc_dt(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class TransactionalQuotaLedger:
    """
    SQLite-backed atomic reservation & settlement ledger separating:
      - Rolling 60s RPM & rolling 60s input-TPM (per quota_pool_id and per model_id)
      - Daily RPD (in DST-safe configured timezone)
      - Monthly cloud request & total-token application budgets (preventing double counting with usage_ledger)
      - Persistent cooldowns across provider, shared pool, and model scopes.
    """

    def __init__(
        self,
        db: Database,
        settings: Settings,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def now_utc(self, now_override: datetime | None = None) -> datetime:
        return _ensure_utc_dt(now_override if now_override is not None else self._clock())

    @staticmethod
    def _row_to_reservation(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "reservation_id": row["reservation_id"],
            "idempotency_key": row["idempotency_key"],
            "provider": row["provider"],
            "model_id": row["model_id"],
            "quota_pool_id": row["quota_pool_id"],
            "project_scope": row["project_scope"],
            "operation": row["operation"],
            "post_id": row["post_id"],
            "job_id": row["job_id"],
            "claim_token": row["claim_token"],
            "claim_generation": row["claim_generation"],
            "state": row["state"],
            "requests_reserved": int(row["requests_reserved"]),
            "estimated_input_tokens": int(row["estimated_input_tokens"]),
            "actual_input_tokens": row["actual_input_tokens"],
            "actual_output_tokens": row["actual_output_tokens"],
            "actual_total_tokens": row["actual_total_tokens"],
            "quota_day_key": row["quota_day_key"],
            "month_key": row["month_key"],
            "counted_against_quota": bool(row["counted_against_quota"]),
            "usage_ledger_recorded": bool(row["usage_ledger_recorded"]),
            "provider_event_recorded": bool(row["provider_event_recorded"]),
            "error_category": row["error_category"],
            "http_status": row["http_status"],
            "retry_after_seconds": row["retry_after_seconds"],
            "reserved_at": row["reserved_at"],
            "expires_at": row["expires_at"],
            "dispatched_at": row["dispatched_at"],
            "settled_at": row["settled_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _row_to_cooldown(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "scope": row["scope"],
            "target_key": row["target_key"],
            "provider": row["provider"],
            "error_category": row["error_category"],
            "reason": row["reason"],
            "retry_after_seconds": row["retry_after_seconds"],
            "cooldown_until": row["cooldown_until"],
            "requires_manual_action": bool(row["requires_manual_action"]),
            "quota_scope_unknown": bool(row["quota_scope_unknown"]),
            "quota_metric": row["quota_metric"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _expire_stale_reservations_conn(self, conn: sqlite3.Connection, *, now_iso: str) -> dict[str, int]:
        cur_undisp = conn.execute(
            """
            UPDATE quota_reservations
            SET state = ?,
                counted_against_quota = 0,
                error_category = 'reservation_expired_undispatched',
                settled_at = ?,
                updated_at = ?
            WHERE state = ? AND expires_at <= ?
            """,
            (
                RESERVATION_STATE_CANCELLED,
                now_iso,
                now_iso,
                RESERVATION_STATE_RESERVED,
                now_iso,
            ),
        )
        cur_disp = conn.execute(
            """
            UPDATE quota_reservations
            SET state = ?,
                counted_against_quota = 1,
                error_category = 'dispatch_outcome_unknown',
                updated_at = ?
            WHERE state = ? AND expires_at <= ?
            """,
            (
                RESERVATION_STATE_UNKNOWN_OUTCOME,
                now_iso,
                RESERVATION_STATE_DISPATCHED,
                now_iso,
            ),
        )
        return {
            "released_undispatched": int(cur_undisp.rowcount),
            "marked_unknown_outcome": int(cur_disp.rowcount),
        }

    def recover_orphaned_reservations(self, *, now_utc: datetime | None = None) -> dict[str, int]:
        """
        Crash-recovery primitive:
        - Automatically cancels & releases expired undispatched ('reserved') reservations.
        - Transitions expired 'dispatched' reservations to conservative 'unknown_outcome'
          keeping capacity counted against quota.
        """
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._expire_stale_reservations_conn(conn, now_iso=now_iso)

    def _enforce_guards(
        self,
        *,
        operation: str,
        model_id: str | None = None,
        post_id: str | None = None,
        expected_privacy_revision: int | None = None,
        expected_evidence_revision: int | None = None,
        job_lease: Any = None,
        similar_post_ids: Sequence[str] = (),
        similar_post_dependencies: Sequence[dict[str, Any]] = (),
        require_post_record: bool = False,
        now_iso: str | None = None,
        check_dispatch_containment: bool = True,
    ) -> None:
        if check_dispatch_containment:
            if self.settings.local_only_mode:
                raise ProviderUnavailableError(
                    "Cloud Gemini quota dispatch is disabled when LOCAL_ONLY_MODE=true.",
                    error_category="local_only_blocked",
                )
            info = evaluate_analysis_dispatch(
                self.db,
                self.settings,
                target_provider="gemini",
                target_model=model_id,
                now_iso=now_iso,
            )
            if not info["dispatch_allowed"]:
                raise AnalysisDispatchBlockedError(
                    f"Analysis dispatch blocked ({info['label']}): {info['reason']}",
                    state=str(info["state"]),
                    processing=info,
                )

        if (
            post_id is not None
            or expected_privacy_revision is not None
            or expected_evidence_revision is not None
            or job_lease is not None
            or similar_post_ids
            or similar_post_dependencies
            or require_post_record
        ):
            ensure_outbound_dispatch_authorized(
                self.db,
                self.settings,
                post_id=post_id,
                expected_privacy_revision=expected_privacy_revision,
                expected_evidence_revision=expected_evidence_revision,
                job_lease=job_lease,
                operation=operation,
                similar_post_ids=similar_post_ids,
                similar_post_dependencies=similar_post_dependencies,
                require_post_record=require_post_record,
            )

    def _get_window_usage_conn(
        self,
        conn: sqlite3.Connection,
        *,
        quota_pool_id: str,
        model_id: str,
        window_60s_start_iso: str,
        quota_day_key: str,
        month_key: str,
    ) -> dict[str, int]:
        pool_min = conn.execute(
            """
            SELECT
                COALESCE(SUM(requests_reserved), 0) AS rpm,
                COALESCE(SUM(COALESCE(actual_input_tokens, estimated_input_tokens)), 0) AS input_tpm
            FROM quota_reservations
            WHERE quota_pool_id = ?
              AND counted_against_quota = 1
              AND reserved_at > ?
            """,
            (quota_pool_id, window_60s_start_iso),
        ).fetchone()
        model_min = conn.execute(
            """
            SELECT
                COALESCE(SUM(requests_reserved), 0) AS rpm,
                COALESCE(SUM(COALESCE(actual_input_tokens, estimated_input_tokens)), 0) AS input_tpm
            FROM quota_reservations
            WHERE model_id = ?
              AND counted_against_quota = 1
              AND reserved_at > ?
            """,
            (model_id, window_60s_start_iso),
        ).fetchone()
        pool_day = conn.execute(
            """
            SELECT COALESCE(SUM(requests_reserved), 0) AS rpd
            FROM quota_reservations
            WHERE quota_pool_id = ?
              AND quota_day_key = ?
              AND counted_against_quota = 1
            """,
            (quota_pool_id, quota_day_key),
        ).fetchone()
        model_day = conn.execute(
            """
            SELECT COALESCE(SUM(requests_reserved), 0) AS rpd
            FROM quota_reservations
            WHERE model_id = ?
              AND quota_day_key = ?
              AND counted_against_quota = 1
            """,
            (model_id, quota_day_key),
        ).fetchone()

        # Monthly cloud budget = settled usage_ledger (cloud) + uncommitted active/unknown reservations
        ledger_month = conn.execute(
            """
            SELECT COALESCE(SUM(requests_count), 0) AS reqs,
                   COALESCE(SUM(tokens_used), 0) AS toks
            FROM usage_ledger
            WHERE month_key = ?
              AND action_type = 'llm_call'
              AND LOWER(provider) = 'gemini'
            """,
            (month_key,),
        ).fetchone()
        pending_month = conn.execute(
            """
            SELECT COALESCE(SUM(requests_reserved), 0) AS reqs,
                   COALESCE(SUM(estimated_input_tokens), 0) AS est_toks
            FROM quota_reservations
            WHERE month_key = ?
              AND LOWER(provider) = 'gemini'
              AND counted_against_quota = 1
              AND usage_ledger_recorded = 0
              AND state IN ('reserved', 'dispatched', 'unknown_outcome')
            """,
            (month_key,),
        ).fetchone()

        return {
            "pool_rpm": int(pool_min["rpm"]),
            "pool_input_tpm": int(pool_min["input_tpm"]),
            "model_rpm": int(model_min["rpm"]),
            "model_input_tpm": int(model_min["input_tpm"]),
            "pool_rpd": int(pool_day["rpd"]),
            "model_rpd": int(model_day["rpd"]),
            "monthly_requests": int(ledger_month["reqs"]) + int(pending_month["reqs"]),
            "monthly_tokens": int(ledger_month["toks"]) + int(pending_month["est_toks"]),
        }

    def get_usage_snapshot(
        self,
        *,
        model_id: str | None = None,
        quota_pool_id: str = DEFAULT_GEMINI_QUOTA_POOL_ID,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        window_60s_start_iso = (now_dt - timedelta(seconds=60)).isoformat()
        quota_day_key, day_start_utc, next_reset_utc = compute_quota_day_window(
            now_dt, self.settings.gemini_quota_reset_timezone
        )
        month_key = now_dt.strftime("%Y-%m")
        eff_model = model_id or self.settings.gemini_model
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._expire_stale_reservations_conn(conn, now_iso=now_iso)
            usage = self._get_window_usage_conn(
                conn,
                quota_pool_id=quota_pool_id,
                model_id=eff_model,
                window_60s_start_iso=window_60s_start_iso,
                quota_day_key=quota_day_key,
                month_key=month_key,
            )
        return {
            **usage,
            "quota_day_key": quota_day_key,
            "day_start_utc": day_start_utc.isoformat(),
            "next_reset_utc": next_reset_utc.isoformat(),
            "month_key": month_key,
            "quota_pool_id": quota_pool_id,
            "model_id": eff_model,
        }

    def _get_blocking_cooldown_conn(
        self,
        conn: sqlite3.Connection,
        *,
        provider: str,
        quota_pool_id: str,
        model_id: str,
        now_iso: str,
    ) -> dict[str, Any] | None:
        conn.execute(
            """
            DELETE FROM quota_cooldowns
            WHERE requires_manual_action = 0
              AND cooldown_until IS NOT NULL
              AND cooldown_until <= ?
            """,
            (now_iso,),
        )
        rows = conn.execute(
            """
            SELECT * FROM quota_cooldowns
            WHERE provider = ?
              AND (
                    (scope = 'provider' AND target_key = ?)
                 OR (scope = 'pool' AND target_key = ?)
                 OR (scope = 'model' AND target_key = ?)
              )
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (provider, provider, quota_pool_id, model_id),
        ).fetchall()
        if rows:
            return self._row_to_cooldown(rows[0])

        conn.execute(
            """
            DELETE FROM provider_suspensions
            WHERE requires_manual_action = 0
              AND suspended_until IS NOT NULL
              AND suspended_until <= ?
            """,
            (now_iso,),
        )
        susp = conn.execute(
            """
            SELECT * FROM provider_suspensions
            WHERE provider = ?
              AND (
                    scope = 'provider'
                 OR (scope = 'pool' AND model = ?)
                 OR (scope = 'model' AND model = ?)
              )
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (provider, quota_pool_id, model_id),
        ).fetchone()
        if susp:
            return {
                "scope": susp["scope"],
                "target_key": susp["model"] or susp["provider"],
                "provider": susp["provider"],
                "error_category": susp["error_category"],
                "reason": susp["reason"],
                "retry_after_seconds": susp["retry_after_seconds"],
                "cooldown_until": susp["suspended_until"],
                "requires_manual_action": bool(susp["requires_manual_action"]),
                "quota_scope_unknown": False,
                "quota_metric": susp["quota_metric"] if "quota_metric" in susp.keys() else None,
            }
        return None

    def list_active_cooldowns(self, *, now_utc: datetime | None = None) -> list[dict[str, Any]]:
        now_iso = self.now_utc(now_utc).isoformat()
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                DELETE FROM quota_cooldowns
                WHERE requires_manual_action = 0
                  AND cooldown_until IS NOT NULL
                  AND cooldown_until <= ?
                """,
                (now_iso,),
            )
            rows = conn.execute("SELECT * FROM quota_cooldowns ORDER BY updated_at DESC").fetchall()
            return [self._row_to_cooldown(r) for r in rows]

    def reserve_for_model(
        self,
        *,
        model_id: str | None = None,
        candidate_model_ids: Sequence[str] | None = None,
        operation: str = "llm_call",
        requires_vision: bool = False,
        requires_json: bool = False,
        estimated_input_tokens: int = 0,
        post_id: str | None = None,
        job_lease: Any = None,
        expected_privacy_revision: int | None = None,
        expected_evidence_revision: int | None = None,
        similar_post_ids: Sequence[str] = (),
        similar_post_dependencies: Sequence[dict[str, Any]] = (),
        require_post_record: bool = False,
        idempotency_key: str | None = None,
        ttl_seconds: float | None = None,
        now_utc: datetime | None = None,
        project_scope: str = "default",
    ) -> dict[str, Any]:
        """
        Ranks eligible candidates BEFORE reservation, then atomically validates and reserves
        ONLY the single selected candidate inside one short SQLite `BEGIN IMMEDIATE` transaction.
        Zero write locks are held across HTTP I/O.
        """
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        eff_ttl = max(1.0, float(ttl_seconds if ttl_seconds is not None else self.settings.quota_reservation_ttl_seconds))
        est_tokens = max(0, int(estimated_input_tokens))

        # 1. Load offline catalog and rank eligible candidates BEFORE opening transaction
        catalog = load_configured_model_catalog(
            self.settings,
            db_entries=self.db.list_model_catalog_entries(provider="gemini"),
        )

        selected: ModelCatalogEntry | None = None
        if model_id is not None:
            requested_entry = catalog.get(model_id.strip())
            ok, rej_reason = is_model_eligible(
                requested_entry,
                operation=operation,
                requires_vision=requires_vision,
                requires_json=requires_json,
                estimated_input_tokens=est_tokens,
                allow_paid_models=self.settings.gemini_allow_paid_models,
            )
            if not ok:
                raise QuotaRejectedError(
                    f"Model '{model_id}' rejected for reservation ({rej_reason}).",
                    reason=rej_reason or "ineligible_model",
                    error_category="model_invalid",
                    requires_manual_action=True,
                    model_id=model_id,
                )
            selected = requested_entry
        else:
            pool_entries: Sequence[ModelCatalogEntry]
            if candidate_model_ids is not None:
                pool_entries = [catalog[mid] for mid in candidate_model_ids if mid in catalog]
                if not pool_entries:
                    raise QuotaRejectedError(
                        "No known eligible models in candidate list.",
                        reason="unknown_model",
                        error_category="model_invalid",
                        requires_manual_action=True,
                    )
            else:
                pool_entries = list(catalog.values())

            ranked = rank_eligible_candidates(
                pool_entries,
                operation=operation,
                requires_vision=requires_vision,
                requires_json=requires_json,
                estimated_input_tokens=est_tokens,
                allow_paid_models=self.settings.gemini_allow_paid_models,
            )
            if not ranked:
                raise QuotaRejectedError(
                    f"No eligible free-tier Gemini model available for operation '{operation}'.",
                    reason="no_eligible_model",
                    error_category="model_invalid",
                    requires_manual_action=True,
                )
            selected = ranked[0]

        assert selected is not None

        # 2. Enforce existing containment, local-only, lease, privacy, dependency & evidence guards
        self._enforce_guards(
            operation=operation,
            model_id=selected.model_id,
            post_id=post_id,
            expected_privacy_revision=expected_privacy_revision,
            expected_evidence_revision=expected_evidence_revision,
            job_lease=job_lease,
            similar_post_ids=similar_post_ids,
            similar_post_dependencies=similar_post_dependencies,
            require_post_record=require_post_record,
            now_iso=now_iso,
        )

        # 3. Compute time windows
        window_60s_start_iso = (now_dt - timedelta(seconds=60)).isoformat()
        quota_day_key, _day_start_utc, next_reset_utc = compute_quota_day_window(
            now_dt, self.settings.gemini_quota_reset_timezone
        )
        month_key = now_dt.strftime("%Y-%m")
        expires_iso = (now_dt + timedelta(seconds=eff_ttl)).isoformat()

        # 4. Validate and reserve ONLY selected candidate inside one short BEGIN IMMEDIATE transaction
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if idempotency_key:
                existing = conn.execute(
                    "SELECT * FROM quota_reservations WHERE idempotency_key = ? LIMIT 1",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None and existing["state"] != RESERVATION_STATE_CANCELLED:
                    return self._row_to_reservation(existing)

            self._expire_stale_reservations_conn(conn, now_iso=now_iso)

            blocking_cd = self._get_blocking_cooldown_conn(
                conn,
                provider=selected.provider,
                quota_pool_id=selected.quota_pool_id,
                model_id=selected.model_id,
                now_iso=now_iso,
            )
            if blocking_cd is not None:
                wait_s = 60.0
                if blocking_cd.get("cooldown_until"):
                    try:
                        rem = (datetime.fromisoformat(blocking_cd["cooldown_until"]) - now_dt).total_seconds()
                        wait_s = max(1.0, rem)
                    except ValueError:
                        wait_s = float(blocking_cd.get("retry_after_seconds") or 60.0)
                raise QuotaRejectedError(
                    f"Active {blocking_cd['scope']} cooldown for '{blocking_cd['target_key']}': {blocking_cd['reason']}",
                    reason=f"cooldown_{blocking_cd['scope']}",
                    retry_after=wait_s,
                    error_category=str(blocking_cd.get("error_category") or "rate_limit"),
                    requires_manual_action=bool(blocking_cd.get("requires_manual_action")),
                    model_id=selected.model_id,
                    quota_pool_id=selected.quota_pool_id,
                )

            usage = self._get_window_usage_conn(
                conn,
                quota_pool_id=selected.quota_pool_id,
                model_id=selected.model_id,
                window_60s_start_iso=window_60s_start_iso,
                quota_day_key=quota_day_key,
                month_key=month_key,
            )

            # Monthly cloud application budget (strictly checked alongside rolling/daily pool limits)
            if usage["monthly_requests"] + 1 > self.settings.monthly_request_budget:
                raise BudgetExceededError(
                    f"Monthly cloud AI (Gemini) budget reached ({usage['monthly_requests']}/{self.settings.monthly_request_budget} requests)."
                )
            if usage["monthly_tokens"] + est_tokens > self.settings.monthly_token_budget:
                raise BudgetExceededError(
                    f"Monthly cloud AI (Gemini) token budget reached ({usage['monthly_tokens']}/{self.settings.monthly_token_budget} tokens)."
                )

            # Rolling 60s RPM (pool and model)
            if selected.rpm_limit is not None:
                if usage["pool_rpm"] + 1 > selected.rpm_limit or usage["model_rpm"] + 1 > selected.rpm_limit:
                    raise QuotaRejectedError(
                        f"Rolling 60s RPM limit reached for pool '{selected.quota_pool_id}' / model '{selected.model_id}' ({max(usage['pool_rpm'], usage['model_rpm'])}/{selected.rpm_limit}).",
                        reason="rpm_limit_exceeded",
                        retry_after=60.0,
                        error_category="rate_limit",
                        model_id=selected.model_id,
                        quota_pool_id=selected.quota_pool_id,
                    )

            # Rolling 60s input TPM (pool and model)
            if selected.tpm_limit is not None:
                if (
                    usage["pool_input_tpm"] + est_tokens > selected.tpm_limit
                    or usage["model_input_tpm"] + est_tokens > selected.tpm_limit
                ):
                    raise QuotaRejectedError(
                        f"Rolling 60s input TPM limit reached for pool '{selected.quota_pool_id}' / model '{selected.model_id}'.",
                        reason="input_tpm_limit_exceeded",
                        retry_after=60.0,
                        error_category="rate_limit",
                        model_id=selected.model_id,
                        quota_pool_id=selected.quota_pool_id,
                    )

            # Daily RPD in DST-safe timezone (pool and model)
            if selected.rpd_limit is not None:
                if usage["pool_rpd"] + 1 > selected.rpd_limit or usage["model_rpd"] + 1 > selected.rpd_limit:
                    until_reset = max(60.0, (next_reset_utc - now_dt).total_seconds())
                    raise QuotaRejectedError(
                        f"Daily RPD limit reached for pool '{selected.quota_pool_id}' / model '{selected.model_id}' ({max(usage['pool_rpd'], usage['model_rpd'])}/{selected.rpd_limit}).",
                        reason="rpd_limit_exceeded",
                        retry_after=until_reset,
                        error_category="daily_quota_exhausted",
                        model_id=selected.model_id,
                        quota_pool_id=selected.quota_pool_id,
                    )

            res_id = str(uuid.uuid4())
            job_id = int(getattr(job_lease, "job_id")) if job_lease is not None and getattr(job_lease, "job_id", None) is not None else None
            claim_token = getattr(job_lease, "claim_token", None) if job_lease is not None else None
            claim_gen = getattr(job_lease, "claim_generation", None) if job_lease is not None else None

            conn.execute(
                """
                INSERT INTO quota_reservations (
                    reservation_id, idempotency_key, provider, model_id, quota_pool_id,
                    project_scope, operation, post_id, job_id, claim_token, claim_generation,
                    state, requests_reserved, estimated_input_tokens,
                    quota_day_key, month_key, counted_against_quota,
                    usage_ledger_recorded, provider_event_recorded,
                    reserved_at, expires_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, 1, 0, 0, ?, ?, ?)
                """,
                (
                    res_id,
                    idempotency_key,
                    selected.provider,
                    selected.model_id,
                    selected.quota_pool_id,
                    project_scope,
                    operation,
                    post_id,
                    job_id,
                    claim_token,
                    claim_gen,
                    RESERVATION_STATE_RESERVED,
                    est_tokens,
                    quota_day_key,
                    month_key,
                    now_iso,
                    expires_iso,
                    now_iso,
                ),
            )
            row = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (res_id,)).fetchone()
            return self._row_to_reservation(row)

    def mark_dispatched(
        self,
        reservation_id: str,
        *,
        post_id: str | None = None,
        expected_privacy_revision: int | None = None,
        expected_evidence_revision: int | None = None,
        job_lease: Any = None,
        similar_post_ids: Sequence[str] = (),
        similar_post_dependencies: Sequence[dict[str, Any]] = (),
        require_post_record: bool = False,
        dispatch_timeout_seconds: float | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """
        Transitions `reserved -> dispatched` immediately before outbound network I/O.
        Re-validates containment, privacy, dependency revisions, evidence revisions, and job lease:
        if any guard fails BEFORE dispatch, atomically cancels the undispatched reservation so capacity
        is released instead of stranded, then raises cleanly.
        """
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        timeout_s = max(1.0, float(dispatch_timeout_seconds if dispatch_timeout_seconds is not None else self.settings.quota_reservation_ttl_seconds))
        new_expires_iso = (now_dt + timedelta(seconds=timeout_s)).isoformat()

        res = self.get_reservation(reservation_id)
        if res is None:
            raise ValueError(f"Unknown quota reservation '{reservation_id}'")

        eff_post_id = post_id if post_id is not None else res["post_id"]
        try:
            self._enforce_guards(
                operation=res["operation"],
                model_id=res["model_id"],
                post_id=eff_post_id,
                expected_privacy_revision=expected_privacy_revision,
                expected_evidence_revision=expected_evidence_revision,
                job_lease=job_lease,
                similar_post_ids=similar_post_ids,
                similar_post_dependencies=similar_post_dependencies,
                require_post_record=require_post_record,
                now_iso=now_iso,
            )
        except Exception:
            self.cancel_reservation(reservation_id, reason="blocked_before_dispatch", now_utc=now_dt)
            raise

        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._expire_stale_reservations_conn(conn, now_iso=now_iso)
            row = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown quota reservation '{reservation_id}'")
            if row["state"] == RESERVATION_STATE_DISPATCHED:
                return self._row_to_reservation(row)
            if row["state"] != RESERVATION_STATE_RESERVED:
                raise QuotaRejectedError(
                    f"Cannot mark reservation '{reservation_id}' dispatched from state '{row['state']}'.",
                    reason=f"invalid_state_{row['state']}",
                    error_category="reservation_invalid_state",
                )
            conn.execute(
                """
                UPDATE quota_reservations
                SET state = ?, dispatched_at = ?, expires_at = ?, updated_at = ?
                WHERE reservation_id = ? AND state = ?
                """,
                (
                    RESERVATION_STATE_DISPATCHED,
                    now_iso,
                    new_expires_iso,
                    now_iso,
                    reservation_id,
                    RESERVATION_STATE_RESERVED,
                ),
            )
            updated = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            return self._row_to_reservation(updated)

    def cancel_reservation(
        self,
        reservation_id: str,
        *,
        reason: str = "cancelled_before_dispatch",
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Cancels an undispatched reservation idempotently and releases reserved quota."""
        now_iso = self.now_utc(now_utc).isoformat()
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown quota reservation '{reservation_id}'")
            if row["state"] == RESERVATION_STATE_CANCELLED:
                return self._row_to_reservation(row)
            if row["state"] != RESERVATION_STATE_RESERVED:
                raise QuotaRejectedError(
                    f"Cannot cancel reservation '{reservation_id}' in state '{row['state']}'.",
                    reason="cannot_cancel_after_dispatch",
                    error_category="reservation_invalid_state",
                )
            conn.execute(
                """
                UPDATE quota_reservations
                SET state = ?,
                    counted_against_quota = 0,
                    error_category = ?,
                    settled_at = ?,
                    updated_at = ?
                WHERE reservation_id = ? AND state = ?
                """,
                (
                    RESERVATION_STATE_CANCELLED,
                    reason[:120],
                    now_iso,
                    now_iso,
                    reservation_id,
                    RESERVATION_STATE_RESERVED,
                ),
            )
            updated = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            return self._row_to_reservation(updated)

    def settle_reservation(
        self,
        reservation_id: str,
        *,
        actual_input_tokens: int | None = None,
        actual_output_tokens: int | None = None,
        actual_total_tokens: int | None = None,
        duration_ms: int = 0,
        record_usage_ledger: bool = True,
        record_provider_event: bool = False,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """
        Idempotently settles a dispatched or unknown_outcome reservation and records actual
        token consumption ONCE in `usage_ledger` (never double-counting).
        Even if a worker lost its lease after HTTP dispatch, usage accounting still succeeds.
        """
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown quota reservation '{reservation_id}'")
            if row["state"] == RESERVATION_STATE_SETTLED:
                return self._row_to_reservation(row)
            if row["state"] == RESERVATION_STATE_CANCELLED:
                raise QuotaRejectedError(
                    f"Cannot settle cancelled reservation '{reservation_id}'.",
                    reason="cannot_settle_cancelled",
                    error_category="reservation_invalid_state",
                )
            if row["state"] == RESERVATION_STATE_FAILED:
                raise QuotaRejectedError(
                    f"Cannot settle already-failed reservation '{reservation_id}'.",
                    reason="cannot_settle_failed",
                    error_category="reservation_invalid_state",
                )

            est_in = int(row["estimated_input_tokens"] or 0)
            in_tok = max(0, int(actual_input_tokens)) if actual_input_tokens is not None else est_in
            out_tok = max(0, int(actual_output_tokens)) if actual_output_tokens is not None else 0
            if actual_total_tokens is not None:
                tot_tok = max(0, int(actual_total_tokens))
            elif actual_input_tokens is not None or actual_output_tokens is not None:
                tot_tok = in_tok + out_tok
            else:
                tot_tok = est_in

            already_ledger = int(row["usage_ledger_recorded"] or 0) == 1
            should_write_ledger = bool(record_usage_ledger and not already_ledger)
            already_event = int(row["provider_event_recorded"] or 0) == 1
            should_write_event = bool(record_provider_event and not already_event)

            conn.execute(
                """
                UPDATE quota_reservations
                SET state = ?,
                    actual_input_tokens = ?,
                    actual_output_tokens = ?,
                    actual_total_tokens = ?,
                    counted_against_quota = 1,
                    usage_ledger_recorded = CASE WHEN ? = 1 THEN 1 ELSE usage_ledger_recorded END,
                    provider_event_recorded = CASE WHEN ? = 1 THEN 1 ELSE provider_event_recorded END,
                    settled_at = ?,
                    updated_at = ?
                WHERE reservation_id = ?
                """,
                (
                    RESERVATION_STATE_SETTLED,
                    in_tok,
                    out_tok,
                    tot_tok,
                    1 if should_write_ledger else 0,
                    1 if should_write_event else 0,
                    now_iso,
                    now_iso,
                    reservation_id,
                ),
            )

            if should_write_ledger:
                ledger_month = now_dt.strftime("%Y-%m")
                ledger_day = now_dt.strftime("%Y-%m-%d")
                conn.execute(
                    """
                    INSERT INTO usage_ledger (
                        month_key, day_key, provider, model, requests_count, tokens_used, action_type, post_id, created_at
                    ) VALUES (?, ?, ?, ?, 1, ?, 'llm_call', ?, ?)
                    """,
                    (
                        ledger_month,
                        ledger_day,
                        row["provider"],
                        row["model_id"],
                        tot_tok,
                        row["post_id"],
                        now_iso,
                    ),
                )

            if should_write_event:
                conn.execute(
                    """
                    INSERT INTO provider_call_events (
                        post_id, operation, provider, model_id, outcome,
                        duration_ms, actual_tokens, estimated_input_tokens,
                        error_category, http_status, retry_after_seconds,
                        used_fallback, sanitized_error, created_at
                    ) VALUES (?, ?, ?, ?, 'success', ?, ?, ?, NULL, 200, NULL, 0, NULL, ?)
                    """,
                    (
                        row["post_id"],
                        row["operation"],
                        row["provider"],
                        row["model_id"],
                        max(0, int(duration_ms)),
                        tot_tok,
                        est_in,
                        now_iso,
                    ),
                )

            updated = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            return self._row_to_reservation(updated)

    def fail_reservation(
        self,
        reservation_id: str,
        *,
        error_category: str = "provider_error",
        http_status: int | None = None,
        retry_after_seconds: float | None = None,
        error_message: str = "",
        duration_ms: int = 0,
        record_provider_event: bool = False,
        quota_scope: str = "unknown",
        quota_metric: str | None = None,
        secrets_to_redact: Sequence[str] = (),
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """
        Idempotently records a post-dispatch failure conservatively (`counted_against_quota=1`,
        `usage_ledger_recorded=0`) and applies structured cooldown rules.
        """
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        safe_err = sanitize_error_message(error_message, [*secrets_to_redact, self.settings.gemini_api_key, self.settings.api_token])[:300]

        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown quota reservation '{reservation_id}'")
            if row["state"] == RESERVATION_STATE_FAILED:
                return self._row_to_reservation(row)
            if row["state"] == RESERVATION_STATE_SETTLED:
                raise QuotaRejectedError(
                    f"Cannot mark already-settled reservation '{reservation_id}' failed.",
                    reason="cannot_fail_settled",
                    error_category="reservation_invalid_state",
                )
            if row["state"] == RESERVATION_STATE_CANCELLED:
                raise QuotaRejectedError(
                    f"Cannot mark cancelled reservation '{reservation_id}' failed.",
                    reason="cannot_fail_cancelled",
                    error_category="reservation_invalid_state",
                )

            already_event = int(row["provider_event_recorded"] or 0) == 1
            should_write_event = bool(record_provider_event and not already_event)
            conn.execute(
                """
                UPDATE quota_reservations
                SET state = ?,
                    counted_against_quota = 1,
                    error_category = ?,
                    http_status = ?,
                    retry_after_seconds = ?,
                    provider_event_recorded = CASE WHEN ? = 1 THEN 1 ELSE provider_event_recorded END,
                    settled_at = ?,
                    updated_at = ?
                WHERE reservation_id = ?
                """,
                (
                    RESERVATION_STATE_FAILED,
                    error_category,
                    http_status,
                    retry_after_seconds,
                    1 if should_write_event else 0,
                    now_iso,
                    now_iso,
                    reservation_id,
                ),
            )
            if should_write_event:
                outcome = "rate_limited" if error_category in ("rate_limit", "daily_quota_exhausted", "quota_exhausted") else "failed"
                conn.execute(
                    """
                    INSERT INTO provider_call_events (
                        post_id, operation, provider, model_id, outcome,
                        duration_ms, actual_tokens, estimated_input_tokens,
                        error_category, http_status, retry_after_seconds,
                        used_fallback, sanitized_error, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        row["post_id"],
                        row["operation"],
                        row["provider"],
                        row["model_id"],
                        outcome,
                        max(0, int(duration_ms)),
                        int(row["estimated_input_tokens"] or 0),
                        error_category,
                        http_status,
                        retry_after_seconds,
                        safe_err or None,
                        now_iso,
                    ),
                )
            updated = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            out_res = self._row_to_reservation(updated)

        if error_category in (
            "auth_error",
            "billing_or_permission",
            "model_invalid",
            "daily_quota_exhausted",
            "quota_exhausted",
            "rate_limit",
            "service_overload",
            "unknown_quota",
        ):
            self.apply_failure_cooldown(
                provider=out_res["provider"],
                model_id=out_res["model_id"],
                quota_pool_id=out_res["quota_pool_id"],
                error_category=error_category,
                reason=safe_err or error_category,
                retry_after_seconds=retry_after_seconds,
                quota_scope=quota_scope,
                quota_metric=quota_metric,
                now_utc=now_dt,
            )
        return out_res

    def apply_failure_cooldown(
        self,
        *,
        provider: str,
        model_id: str,
        quota_pool_id: str = DEFAULT_GEMINI_QUOTA_POOL_ID,
        error_category: str,
        reason: str,
        retry_after_seconds: float | None = None,
        quota_scope: str = "unknown",
        quota_metric: str | None = None,
        now_utc: datetime | None = None,
        minimum_backoff_seconds: float = 15.0,
    ) -> dict[str, Any]:
        """
        Persists cooldown/suspension state across restarts without causing retry storms or
        draining alternative models when quota scope is unknown or pool-shared.
        """
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        clean_reason = sanitize_error_message(reason, [self.settings.gemini_api_key, self.settings.api_token])[:300] or error_category
        norm_scope = (quota_scope or "unknown").strip().lower()
        scope_unknown = norm_scope in ("unknown", "")

        requires_manual = error_category in ("auth_error", "billing_or_permission", "model_invalid")
        if error_category in ("auth_error", "billing_or_permission"):
            cd_scope = "provider"
            target_key = provider
            cooldown_until: str | None = None
            eff_delay = None
        elif error_category == "model_invalid":
            cd_scope = "model"
            target_key = model_id
            cooldown_until = None
            eff_delay = None
        elif error_category == "daily_quota_exhausted":
            _dk, _start, next_reset_utc = compute_quota_day_window(
                now_dt, self.settings.gemini_quota_reset_timezone
            )
            reset_delay = max(float(minimum_backoff_seconds), (next_reset_utc - now_dt).total_seconds())
            eff_delay = max(reset_delay, float(retry_after_seconds or 0.0))
            cooldown_until = (now_dt + timedelta(seconds=eff_delay)).isoformat()
            if norm_scope == "model_isolated":
                cd_scope, target_key = "model", model_id
            elif norm_scope == "pool":
                cd_scope, target_key = "pool", quota_pool_id
            else:
                # Unknown or provider-wide quota scope -> block entire provider cleanly so other models are NOT drained!
                cd_scope, target_key = "provider", provider
        else:
            default_wait = 60.0 if error_category in ("rate_limit", "service_overload", "unknown_quota") else 30.0
            eff_delay = max(float(minimum_backoff_seconds), float(retry_after_seconds if retry_after_seconds is not None else default_wait))
            cooldown_until = (now_dt + timedelta(seconds=eff_delay)).isoformat()
            if norm_scope == "model_isolated":
                cd_scope, target_key = "model", model_id
            elif norm_scope == "pool":
                cd_scope, target_key = "pool", quota_pool_id
            else:
                # Never assume distinct models are independent when quota scope is unknown
                cd_scope, target_key = "provider", provider

        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT INTO quota_cooldowns (
                    scope, target_key, provider, error_category, reason,
                    retry_after_seconds, cooldown_until, requires_manual_action,
                    quota_scope_unknown, quota_metric, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scope, target_key) DO UPDATE SET
                    provider = excluded.provider,
                    error_category = excluded.error_category,
                    reason = excluded.reason,
                    retry_after_seconds = excluded.retry_after_seconds,
                    cooldown_until = excluded.cooldown_until,
                    requires_manual_action = excluded.requires_manual_action,
                    quota_scope_unknown = excluded.quota_scope_unknown,
                    quota_metric = excluded.quota_metric,
                    updated_at = excluded.updated_at
                """,
                (
                    cd_scope,
                    target_key,
                    provider,
                    error_category,
                    clean_reason,
                    eff_delay,
                    cooldown_until,
                    1 if requires_manual else 0,
                    1 if scope_unknown else 0,
                    quota_metric,
                    now_iso,
                    now_iso,
                ),
            )
            susp_model = "" if cd_scope == "provider" else target_key
            conn.execute(
                """
                INSERT INTO provider_suspensions (
                    provider, scope, model, error_category, reason,
                    retry_after_seconds, suspended_until, requires_manual_action,
                    quota_metric, suspended_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, scope, model) DO UPDATE SET
                    error_category = excluded.error_category,
                    reason = excluded.reason,
                    retry_after_seconds = excluded.retry_after_seconds,
                    suspended_until = excluded.suspended_until,
                    requires_manual_action = excluded.requires_manual_action,
                    quota_metric = excluded.quota_metric,
                    suspended_at = excluded.suspended_at,
                    updated_at = excluded.updated_at
                """,
                (
                    provider,
                    cd_scope,
                    susp_model,
                    error_category,
                    clean_reason,
                    eff_delay,
                    cooldown_until,
                    1 if requires_manual else 0,
                    quota_metric,
                    now_iso,
                    now_iso,
                ),
            )
            row = conn.execute(
                "SELECT * FROM quota_cooldowns WHERE scope = ? AND target_key = ?",
                (cd_scope, target_key),
            ).fetchone()
            return self._row_to_cooldown(row)

    def get_reservation(self, reservation_id: str) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM quota_reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
            return self._row_to_reservation(row) if row else None
