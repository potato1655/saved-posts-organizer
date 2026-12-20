"""Transactional SQLite quota ledger, DST-safe reset windows, bound reservations, and cooldown primitives."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
import hashlib
import json
import sqlite3
from typing import Any, Callable, Sequence
import uuid
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.config import Settings
from app.containment import AnalysisDispatchBlockedError, evaluate_analysis_dispatch
from app.db import Database, JobLeaseContext, StaleLeaseError
from app.privacy import (
    DependencyPrivacyRevokedError,
    PrivacyRevokedMidRunError,
    StaleEvidenceMidRunError,
    _is_similar_post_restricted_for_cloud,
    classify_post_privacy,
    ensure_outbound_dispatch_authorized,
    resolve_outbound_privacy_policy,
    resolve_target_is_external_cloud,
    validate_similar_post_dependencies,
)
from app.providers.base import (
    BudgetExceededError,
    ProviderUnavailableError,
    RateLimitError,
    normalize_usage_provenance,
    sanitize_error_message,
)
from app.providers.model_catalog import (
    DEFAULT_GEMINI_QUOTA_POOL_ID,
    ModelCatalogEntry,
    is_model_eligible,
    load_configured_model_catalog,
    rank_eligible_candidates,
    strictest_limit,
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

PERMITTED_STATE_TRANSITIONS: dict[str, frozenset[str]] = {
    RESERVATION_STATE_RESERVED: frozenset(
        {RESERVATION_STATE_DISPATCHED, RESERVATION_STATE_CANCELLED}
    ),
    RESERVATION_STATE_DISPATCHED: frozenset(
        {RESERVATION_STATE_SETTLED, RESERVATION_STATE_FAILED, RESERVATION_STATE_UNKNOWN_OUTCOME}
    ),
    RESERVATION_STATE_UNKNOWN_OUTCOME: frozenset(
        {RESERVATION_STATE_SETTLED, RESERVATION_STATE_FAILED}
    ),
    RESERVATION_STATE_SETTLED: frozenset(),
    RESERVATION_STATE_FAILED: frozenset(),
    RESERVATION_STATE_CANCELLED: frozenset(),
}


def _nth_sunday_of_month(year: int, month: int, nth: int) -> datetime:
    first = datetime(year, month, 1)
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
        start_local, end_local = self._dst_bounds_local(naive_utc.year)
        spring_utc = start_local + timedelta(hours=8)
        fall_utc = end_local + timedelta(hours=7)
        if spring_utc <= naive_utc < fall_utc:
            local_naive = naive_utc - timedelta(hours=7)
            return local_naive.replace(tzinfo=self, fold=0)
        local_naive = naive_utc - timedelta(hours=8)
        in_fold = fall_utc <= naive_utc < fall_utc + timedelta(hours=1)
        return local_naive.replace(tzinfo=self, fold=1 if in_fold else 0)


_PACIFIC_FALLBACK_TZ = _USPacificTimeZone()


def resolve_quota_timezone(tz_name: str = "America/Los_Angeles") -> tzinfo:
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
    """Raised when quota reservation, dispatch revalidation, or state transition fails cleanly."""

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


def _json_loads_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _extract_lease_tuple(job_lease: Any) -> tuple[int | None, str | None, int | None]:
    if job_lease is None:
        return None, None, None
    if isinstance(job_lease, dict):
        jid = job_lease.get("job_id")
        tok = job_lease.get("claim_token")
        gen = job_lease.get("claim_generation")
    else:
        jid = getattr(job_lease, "job_id", None)
        tok = getattr(job_lease, "claim_token", None)
        gen = getattr(job_lease, "claim_generation", None)
    return (
        int(jid) if jid is not None else None,
        str(tok) if tok is not None else None,
        int(gen) if gen is not None else None,
    )


def _normalize_dep_inputs(
    similar_post_ids: Sequence[str] | None,
    similar_post_dependencies: Sequence[dict[str, Any]] | None,
    *,
    operation: str = "llm_call",
    post_id: str | None = None,
) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    id_set: set[str] = {str(x).strip() for x in (similar_post_ids or ()) if str(x or "").strip()}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for dep in similar_post_dependencies or ():
        if not isinstance(dep, dict):
            raise DependencyPrivacyRevokedError(
                "Related-post dependency descriptor must be a mapping.",
                post_id=post_id,
                operation=operation,
                reason="invalid_dependency_descriptor",
            )
        dep_id = str(dep.get("post_id") or "").strip()
        if not dep_id:
            raise DependencyPrivacyRevokedError(
                "Related-post dependency descriptor missing post_id.",
                post_id=post_id,
                operation=operation,
                reason="invalid_dependency_descriptor",
            )
        id_set.add(dep_id)
        norm_dep: dict[str, Any] = {"post_id": dep_id}
        if dep.get("privacy_revision") is not None:
            norm_dep["privacy_revision"] = int(dep["privacy_revision"])
        if dep.get("evidence_revision") is not None:
            norm_dep["evidence_revision"] = int(dep["evidence_revision"])
        grouped.setdefault(dep_id, []).append(norm_dep)
    return sorted(id_set), grouped


def build_canonical_reservation_context(
    *,
    provider: str,
    model_id: str,
    requested_model_id: str | None,
    candidate_model_ids: Sequence[str] | None,
    quota_pool_id: str,
    project_scope: str,
    operation: str,
    requires_vision: bool,
    requires_json: bool,
    post_id: str | None,
    expected_privacy_revision: int | None,
    expected_evidence_revision: int | None,
    similar_post_ids: Sequence[str],
    similar_post_dependencies: Sequence[dict[str, Any]],
    require_post_record: bool,
    job_id: int | None,
    claim_token: str | None,
    claim_generation: int | None,
    estimated_input_tokens: int,
    reserved_output_token_allowance: int,
    allow_unknown_limits: bool,
) -> tuple[dict[str, Any], str]:
    """
    Constructs a canonical immutable authorization & accounting context dictionary
    and deterministic SHA-256 digest without storing private post text.
    """
    canon_cands = (
        sorted({str(m).strip() for m in candidate_model_ids if str(m or "").strip()})
        if candidate_model_ids is not None
        else None
    )
    canon_deps = sorted(
        (
            {
                "post_id": str(d["post_id"]),
                "privacy_revision": int(d["privacy_revision"]),
                "evidence_revision": int(d["evidence_revision"]),
            }
            for d in similar_post_dependencies
        ),
        key=lambda d: (d["post_id"], d["privacy_revision"], d["evidence_revision"]),
    )
    ctx: dict[str, Any] = {
        "provider": str(provider),
        "model_id": str(model_id),
        "requested_model_id": (requested_model_id.strip() if requested_model_id is not None else None),
        "candidate_model_ids": canon_cands,
        "quota_pool_id": str(quota_pool_id),
        "project_scope": str(project_scope),
        "operation": str(operation),
        "requires_vision": bool(requires_vision),
        "requires_json": bool(requires_json),
        "post_id": (str(post_id) if post_id is not None else None),
        "expected_privacy_revision": (int(expected_privacy_revision) if expected_privacy_revision is not None else None),
        "expected_evidence_revision": (int(expected_evidence_revision) if expected_evidence_revision is not None else None),
        "similar_post_ids": sorted({str(x).strip() for x in similar_post_ids if str(x or "").strip()}),
        "similar_post_dependencies": canon_deps,
        "require_post_record": bool(require_post_record),
        "job_id": (int(job_id) if job_id is not None else None),
        "claim_token": (str(claim_token) if claim_token is not None else None),
        "claim_generation": (int(claim_generation) if claim_generation is not None else None),
        "estimated_input_tokens": int(estimated_input_tokens),
        "reserved_output_token_allowance": int(reserved_output_token_allowance),
        "allow_unknown_limits": bool(allow_unknown_limits),
    }
    encoded = json.dumps(ctx, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return ctx, hashlib.sha256(encoded).hexdigest()


class TransactionalQuotaLedger:
    """
    SQLite-backed atomic reservation & settlement ledger enforcing:
      - Four accounting dimensions: provider/project, shared pool, individual model, monthly app budget
      - Dispatch-time rolling 60s RPM & input-TPM + DST-safe daily RPD + monthly total-token allowance
      - Immutable bound authorization context (`post_id`, `operation`, `model_id`, revisions, dependencies, lease)
      - Explicit strict state machine (`reserved` -> `dispatched` -> `settled`/`failed`/`unknown_outcome`, `reserved` -> `cancelled`)
      - Zero SQLite write locks held during HTTP I/O & zero double-counting with `usage_ledger`.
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
        keys = set(row.keys())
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
            "reserved_output_token_allowance": int(row["reserved_output_token_allowance"] or 0)
            if "reserved_output_token_allowance" in keys
            else 0,
            "actual_input_tokens": row["actual_input_tokens"],
            "actual_output_tokens": row["actual_output_tokens"],
            "actual_total_tokens": row["actual_total_tokens"],
            "usage_provenance": row["usage_provenance"] if "usage_provenance" in keys else "unknown",
            "quota_day_key": row["quota_day_key"],
            "month_key": row["month_key"],
            "counted_against_quota": bool(row["counted_against_quota"]),
            "usage_ledger_recorded": bool(row["usage_ledger_recorded"]),
            "provider_event_recorded": bool(row["provider_event_recorded"]),
            "bound_post_id": row["bound_post_id"] if "bound_post_id" in keys else row["post_id"],
            "bound_provider": row["bound_provider"] if "bound_provider" in keys else row["provider"],
            "bound_quota_pool_id": row["bound_quota_pool_id"] if "bound_quota_pool_id" in keys else row["quota_pool_id"],
            "bound_operation": row["bound_operation"] if "bound_operation" in keys else row["operation"],
            "bound_model_id": row["bound_model_id"] if "bound_model_id" in keys else row["model_id"],
            "bound_requires_vision": bool(row["bound_requires_vision"]) if "bound_requires_vision" in keys else False,
            "bound_requires_json": bool(row["bound_requires_json"]) if "bound_requires_json" in keys else False,
            "bound_allow_unknown_limits": bool(row["bound_allow_unknown_limits"])
            if "bound_allow_unknown_limits" in keys
            else False,
            "bound_expected_privacy_revision": row["bound_expected_privacy_revision"]
            if "bound_expected_privacy_revision" in keys
            else None,
            "bound_expected_evidence_revision": row["bound_expected_evidence_revision"]
            if "bound_expected_evidence_revision" in keys
            else None,
            "bound_similar_post_ids": _json_loads_list(row["bound_similar_post_ids_json"])
            if "bound_similar_post_ids_json" in keys
            else [],
            "bound_similar_dependencies": _json_loads_list(row["bound_similar_dependencies_json"])
            if "bound_similar_dependencies_json" in keys
            else [],
            "bound_require_post_record": bool(row["bound_require_post_record"])
            if "bound_require_post_record" in keys
            else bool(row["post_id"]),
            "bound_job_id": row["bound_job_id"] if "bound_job_id" in keys else row["job_id"],
            "bound_claim_token": row["bound_claim_token"] if "bound_claim_token" in keys else row["claim_token"],
            "bound_claim_generation": row["bound_claim_generation"]
            if "bound_claim_generation" in keys
            else row["claim_generation"],
            "bound_context_hash": row["bound_context_hash"] if "bound_context_hash" in keys else "",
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

    def _resolve_effective_ceilings_conn(
        self,
        conn: sqlite3.Connection,
        entry: ModelCatalogEntry,
        *,
        project_scope: str,
    ) -> dict[str, int | None | bool]:
        pool_row = conn.execute(
            "SELECT rpm_limit, tpm_limit, rpd_limit, project_scope FROM quota_pools WHERE quota_pool_id = ?",
            (entry.quota_pool_id,),
        ).fetchone()
        pool_rpm = pool_row["rpm_limit"] if pool_row is not None else None
        pool_tpm = pool_row["tpm_limit"] if pool_row is not None else None
        pool_rpd = pool_row["rpd_limit"] if pool_row is not None else None

        project_rpm = strictest_limit(self.settings.gemini_project_rpm_limit, self.settings.gemini_rpm_limit)
        project_tpm = strictest_limit(self.settings.gemini_project_tpm_limit, self.settings.gemini_tpm_limit)
        project_rpd = strictest_limit(self.settings.gemini_project_rpd_limit, self.settings.gemini_rpd_limit)

        eff_pool_rpm = strictest_limit(pool_rpm, project_rpm)
        eff_pool_tpm = strictest_limit(pool_tpm, project_tpm)
        eff_pool_rpd = strictest_limit(pool_rpd, project_rpd)

        eff_model_rpm = strictest_limit(entry.rpm_limit, eff_pool_rpm)
        eff_model_tpm = strictest_limit(entry.tpm_limit, eff_pool_tpm)
        eff_model_rpd = strictest_limit(entry.rpd_limit, eff_pool_rpd)

        has_known = any(v is not None for v in (eff_model_rpm, eff_model_tpm, eff_model_rpd))
        return {
            "project_rpm": project_rpm,
            "project_tpm": project_tpm,
            "project_rpd": project_rpd,
            "pool_rpm": eff_pool_rpm,
            "pool_tpm": eff_pool_tpm,
            "pool_rpd": eff_pool_rpd,
            "model_rpm": eff_model_rpm,
            "model_tpm": eff_model_tpm,
            "model_rpd": eff_model_rpd,
            "has_known_ceiling": has_known,
        }

    def _get_window_usage_conn(
        self,
        conn: sqlite3.Connection,
        *,
        provider: str = "gemini",
        project_scope: str = "default",
        quota_pool_id: str,
        model_id: str,
        window_60s_start_iso: str,
        quota_day_key: str,
        month_key: str,
        now_iso: str | None = None,
        exclude_reservation_id: str | None = None,
    ) -> dict[str, int]:
        excl_sql = " AND reservation_id != ? " if exclude_reservation_id else ""
        excl_arg: tuple[Any, ...] = (exclude_reservation_id,) if exclude_reservation_id else ()
        live_undisp_sql = " AND NOT (state = 'reserved' AND expires_at <= ?) " if now_iso else ""
        live_undisp_arg: tuple[Any, ...] = (now_iso,) if now_iso else ()

        # Rolling 60-second windows measure from actual dispatch time when dispatched,
        # else from reservation creation time while pending.
        proj_min = conn.execute(
            f"""
            SELECT
                COALESCE(SUM(requests_reserved), 0) AS rpm,
                COALESCE(SUM(COALESCE(actual_input_tokens, estimated_input_tokens)), 0) AS input_tpm
            FROM quota_reservations
            WHERE LOWER(provider) = LOWER(?)
              AND project_scope = ?
              AND counted_against_quota = 1
              AND COALESCE(dispatched_at, reserved_at) > ?
              {live_undisp_sql}
              {excl_sql}
            """,
            (provider, project_scope, window_60s_start_iso, *live_undisp_arg, *excl_arg),
        ).fetchone()
        pool_min = conn.execute(
            f"""
            SELECT
                COALESCE(SUM(requests_reserved), 0) AS rpm,
                COALESCE(SUM(COALESCE(actual_input_tokens, estimated_input_tokens)), 0) AS input_tpm
            FROM quota_reservations
            WHERE quota_pool_id = ?
              AND counted_against_quota = 1
              AND COALESCE(dispatched_at, reserved_at) > ?
              {live_undisp_sql}
              {excl_sql}
            """,
            (quota_pool_id, window_60s_start_iso, *live_undisp_arg, *excl_arg),
        ).fetchone()
        model_min = conn.execute(
            f"""
            SELECT
                COALESCE(SUM(requests_reserved), 0) AS rpm,
                COALESCE(SUM(COALESCE(actual_input_tokens, estimated_input_tokens)), 0) AS input_tpm
            FROM quota_reservations
            WHERE model_id = ?
              AND counted_against_quota = 1
              AND COALESCE(dispatched_at, reserved_at) > ?
              {live_undisp_sql}
              {excl_sql}
            """,
            (model_id, window_60s_start_iso, *live_undisp_arg, *excl_arg),
        ).fetchone()

        proj_day = conn.execute(
            f"""
            SELECT COALESCE(SUM(requests_reserved), 0) AS rpd
            FROM quota_reservations
            WHERE LOWER(provider) = LOWER(?)
              AND project_scope = ?
              AND quota_day_key = ?
              AND counted_against_quota = 1
              {live_undisp_sql}
              {excl_sql}
            """,
            (provider, project_scope, quota_day_key, *live_undisp_arg, *excl_arg),
        ).fetchone()
        pool_day = conn.execute(
            f"""
            SELECT COALESCE(SUM(requests_reserved), 0) AS rpd
            FROM quota_reservations
            WHERE quota_pool_id = ?
              AND quota_day_key = ?
              AND counted_against_quota = 1
              {live_undisp_sql}
              {excl_sql}
            """,
            (quota_pool_id, quota_day_key, *live_undisp_arg, *excl_arg),
        ).fetchone()
        model_day = conn.execute(
            f"""
            SELECT COALESCE(SUM(requests_reserved), 0) AS rpd
            FROM quota_reservations
            WHERE model_id = ?
              AND quota_day_key = ?
              AND counted_against_quota = 1
              {live_undisp_sql}
              {excl_sql}
            """,
            (model_id, quota_day_key, *live_undisp_arg, *excl_arg),
        ).fetchone()

        inflight_row = conn.execute(
            f"""
            SELECT COALESCE(SUM(requests_reserved), 0) AS inflight
            FROM quota_reservations
            WHERE LOWER(provider) = LOWER(?)
              AND project_scope = ?
              AND counted_against_quota = 1
              AND state IN ('reserved', 'dispatched', 'unknown_outcome')
              {live_undisp_sql}
              {excl_sql}
            """,
            (provider, project_scope, *live_undisp_arg, *excl_arg),
        ).fetchone()

        # Monthly cloud budget = settled usage_ledger (cloud) + uncommitted active/unknown/failed reservations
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
            f"""
            SELECT COALESCE(SUM(requests_reserved), 0) AS reqs,
                   COALESCE(
                       SUM(
                           CASE
                               WHEN state = 'failed' THEN estimated_input_tokens
                               ELSE estimated_input_tokens + COALESCE(reserved_output_token_allowance, 0)
                           END
                       ),
                       0
                   ) AS est_toks
            FROM quota_reservations
            WHERE month_key = ?
              AND LOWER(provider) = 'gemini'
              AND counted_against_quota = 1
              AND usage_ledger_recorded = 0
              AND state IN ('reserved', 'dispatched', 'unknown_outcome', 'failed')
              {live_undisp_sql}
              {excl_sql}
            """,
            (month_key, *live_undisp_arg, *excl_arg),
        ).fetchone()

        return {
            "project_rpm": int(proj_min["rpm"]),
            "project_input_tpm": int(proj_min["input_tpm"]),
            "pool_rpm": int(pool_min["rpm"]),
            "pool_input_tpm": int(pool_min["input_tpm"]),
            "model_rpm": int(model_min["rpm"]),
            "model_input_tpm": int(model_min["input_tpm"]),
            "project_rpd": int(proj_day["rpd"]),
            "pool_rpd": int(pool_day["rpd"]),
            "model_rpd": int(model_day["rpd"]),
            "project_inflight": int(inflight_row["inflight"]),
            "monthly_requests": int(ledger_month["reqs"]) + int(pending_month["reqs"]),
            "monthly_tokens": int(ledger_month["toks"]) + int(pending_month["est_toks"]),
        }

    def get_usage_snapshot(
        self,
        *,
        model_id: str | None = None,
        quota_pool_id: str = DEFAULT_GEMINI_QUOTA_POOL_ID,
        project_scope: str | None = None,
        now_utc: datetime | None = None,
        read_only: bool = False,
    ) -> dict[str, Any]:
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        window_60s_start_iso = (now_dt - timedelta(seconds=60)).isoformat()
        quota_day_key, day_start_utc, next_reset_utc = compute_quota_day_window(
            now_dt, self.settings.gemini_quota_reset_timezone
        )
        month_key = now_dt.strftime("%Y-%m")
        eff_model = model_id or self.settings.gemini_model
        eff_proj = (project_scope or self.settings.gemini_project_scope).strip() or "default"
        with self.db.connect() as conn:
            if not read_only:
                conn.execute("BEGIN IMMEDIATE")
                self._expire_stale_reservations_conn(conn, now_iso=now_iso)
            usage = self._get_window_usage_conn(
                conn,
                provider="gemini",
                project_scope=eff_proj,
                quota_pool_id=quota_pool_id,
                model_id=eff_model,
                window_60s_start_iso=window_60s_start_iso,
                quota_day_key=quota_day_key,
                month_key=month_key,
                now_iso=now_iso,
            )
        return {
            **usage,
            "quota_day_key": quota_day_key,
            "day_start_utc": day_start_utc.isoformat(),
            "next_reset_utc": next_reset_utc.isoformat(),
            "month_key": month_key,
            "quota_pool_id": quota_pool_id,
            "project_scope": eff_proj,
            "model_id": eff_model,
        }

    def _get_blocking_cooldown_conn(
        self,
        conn: sqlite3.Connection,
        *,
        provider: str,
        project_scope: str,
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
                 OR (scope = 'project' AND target_key = ?)
                 OR (scope = 'pool' AND target_key = ?)
                 OR (scope = 'model' AND target_key = ?)
              )
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (provider, provider, project_scope, quota_pool_id, model_id),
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
                 OR (scope = 'project' AND model = ?)
                 OR (scope = 'pool' AND model = ?)
                 OR (scope = 'model' AND model = ?)
              )
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (provider, project_scope, quota_pool_id, model_id),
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

    def list_active_cooldowns(
        self,
        *,
        now_utc: datetime | None = None,
        read_only: bool = False,
    ) -> list[dict[str, Any]]:
        now_iso = self.now_utc(now_utc).isoformat()
        with self.db.connect() as conn:
            if read_only:
                rows = conn.execute(
                    """
                    SELECT * FROM quota_cooldowns
                    WHERE requires_manual_action = 1
                       OR cooldown_until IS NULL
                       OR cooldown_until > ?
                    ORDER BY updated_at DESC
                    """,
                    (now_iso,),
                ).fetchall()
                return [self._row_to_cooldown(r) for r in rows]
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

    def _validate_capacity_and_cooldowns_conn(
        self,
        conn: sqlite3.Connection,
        entry: ModelCatalogEntry,
        *,
        project_scope: str,
        est_input_tokens: int,
        est_output_allowance: int,
        allow_unknown_limits: bool,
        now_dt: datetime,
        now_iso: str,
        exclude_reservation_id: str | None = None,
    ) -> tuple[str, str]:
        blocking_cd = self._get_blocking_cooldown_conn(
            conn,
            provider=entry.provider,
            project_scope=project_scope,
            quota_pool_id=entry.quota_pool_id,
            model_id=entry.model_id,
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
                model_id=entry.model_id,
                quota_pool_id=entry.quota_pool_id,
            )

        ceilings = self._resolve_effective_ceilings_conn(conn, entry, project_scope=project_scope)
        if not ceilings["has_known_ceiling"] and not (allow_unknown_limits or self.settings.gemini_allow_unknown_quota_dispatch):
            raise QuotaRejectedError(
                f"Quota ceilings are unconfigured/unknown for model '{entry.model_id}' and pool '{entry.quota_pool_id}'.",
                reason="unknown_quota_limits",
                retry_after=60.0,
                error_category="quota_exhausted",
                requires_manual_action=True,
                model_id=entry.model_id,
                quota_pool_id=entry.quota_pool_id,
            )

        window_60s_start_iso = (now_dt - timedelta(seconds=60)).isoformat()
        quota_day_key, _day_start_utc, next_reset_utc = compute_quota_day_window(
            now_dt, self.settings.gemini_quota_reset_timezone
        )
        month_key = now_dt.strftime("%Y-%m")

        usage = self._get_window_usage_conn(
            conn,
            provider=entry.provider,
            project_scope=project_scope,
            quota_pool_id=entry.quota_pool_id,
            model_id=entry.model_id,
            window_60s_start_iso=window_60s_start_iso,
            quota_day_key=quota_day_key,
            month_key=month_key,
            now_iso=now_iso,
            exclude_reservation_id=exclude_reservation_id,
        )

        # Conservative unknown-limit pacing when caller explicitly opts in
        if not ceilings["has_known_ceiling"]:
            max_inf = max(1, int(self.settings.gemini_unknown_quota_max_inflight))
            if usage["project_inflight"] + 1 > max_inf:
                raise QuotaRejectedError(
                    f"Conservative unknown-quota concurrency cap ({usage['project_inflight']}/{max_inf}) reached for project '{project_scope}'.",
                    reason="unknown_quota_inflight_cap",
                    retry_after=30.0,
                    error_category="rate_limit",
                    model_id=entry.model_id,
                    quota_pool_id=entry.quota_pool_id,
                )

        # Monthly cloud application budget (requests + total tokens with conservative output allowance)
        if usage["monthly_requests"] + 1 > self.settings.monthly_request_budget:
            raise BudgetExceededError(
                f"Monthly cloud AI (Gemini) budget reached ({usage['monthly_requests']}/{self.settings.monthly_request_budget} requests)."
            )
        if usage["monthly_tokens"] + est_input_tokens + est_output_allowance > self.settings.monthly_token_budget:
            raise BudgetExceededError(
                f"Monthly cloud AI (Gemini) token budget reached ({usage['monthly_tokens']}/{self.settings.monthly_token_budget} tokens)."
            )

        # Project, Pool, and Model RPM checks
        for dim_name, used_val, lim_val in (
            (f"project '{project_scope}'", usage["project_rpm"], ceilings["project_rpm"]),
            (f"pool '{entry.quota_pool_id}'", usage["pool_rpm"], ceilings["pool_rpm"]),
            (f"model '{entry.model_id}'", usage["model_rpm"], ceilings["model_rpm"]),
        ):
            if lim_val is not None and used_val + 1 > int(lim_val):
                raise QuotaRejectedError(
                    f"Rolling 60s RPM limit reached for {dim_name} ({used_val}/{lim_val}).",
                    reason="rpm_limit_exceeded",
                    retry_after=60.0,
                    error_category="rate_limit",
                    model_id=entry.model_id,
                    quota_pool_id=entry.quota_pool_id,
                )

        # Project, Pool, and Model input-TPM checks (input tokens ONLY)
        for dim_name, used_val, lim_val in (
            (f"project '{project_scope}'", usage["project_input_tpm"], ceilings["project_tpm"]),
            (f"pool '{entry.quota_pool_id}'", usage["pool_input_tpm"], ceilings["pool_tpm"]),
            (f"model '{entry.model_id}'", usage["model_input_tpm"], ceilings["model_tpm"]),
        ):
            if lim_val is not None and used_val + est_input_tokens > int(lim_val):
                raise QuotaRejectedError(
                    f"Rolling 60s input TPM limit reached for {dim_name} ({used_val}/{lim_val}).",
                    reason="input_tpm_limit_exceeded",
                    retry_after=60.0,
                    error_category="rate_limit",
                    model_id=entry.model_id,
                    quota_pool_id=entry.quota_pool_id,
                )

        # Project, Pool, and Model daily RPD checks (in DST-safe configured timezone)
        until_reset = max(60.0, (next_reset_utc - now_dt).total_seconds())
        for dim_name, used_val, lim_val in (
            (f"project '{project_scope}'", usage["project_rpd"], ceilings["project_rpd"]),
            (f"pool '{entry.quota_pool_id}'", usage["pool_rpd"], ceilings["pool_rpd"]),
            (f"model '{entry.model_id}'", usage["model_rpd"], ceilings["model_rpd"]),
        ):
            if lim_val is not None and used_val + 1 > int(lim_val):
                raise QuotaRejectedError(
                    f"Daily RPD limit reached for {dim_name} ({used_val}/{lim_val}).",
                    reason="rpd_limit_exceeded",
                    retry_after=until_reset,
                    error_category="daily_quota_exhausted",
                    model_id=entry.model_id,
                    quota_pool_id=entry.quota_pool_id,
                )

        return quota_day_key, month_key

    def reserve_for_model(
        self,
        *,
        model_id: str | None = None,
        candidate_model_ids: Sequence[str] | None = None,
        operation: str = "llm_call",
        requires_vision: bool = False,
        requires_json: bool = False,
        estimated_input_tokens: int = 0,
        estimated_output_tokens: int | None = None,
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
        project_scope: str | None = None,
        allow_unknown_limits: bool | None = None,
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
        eff_out_allowance = (
            max(0, int(estimated_output_tokens))
            if estimated_output_tokens is not None
            else max(0, int(self.settings.gemini_default_output_token_allowance))
        )
        eff_proj = (project_scope or self.settings.gemini_project_scope).strip() or "default"
        eff_allow_unknown = (
            bool(allow_unknown_limits)
            if allow_unknown_limits is not None
            else bool(self.settings.gemini_allow_unknown_quota_dispatch)
        )

        # Fail closed on cross-post lease mismatch before reservation
        if job_lease is not None and post_id is not None:
            lease_post = getattr(job_lease, "post_id", None) if not isinstance(job_lease, dict) else job_lease.get("post_id")
            if lease_post and str(lease_post) != str(post_id):
                raise StaleLeaseError(
                    f"Job lease belongs to post '{lease_post}', cannot bind reservation to post '{post_id}'."
                )

        # 0. Enforce global local-only & containment gates BEFORE model catalog / quota checks
        self._enforce_guards(
            operation=operation,
            model_id=model_id,
            now_iso=now_iso,
            check_dispatch_containment=True,
        )

        # 1. Load offline catalog and rank eligible candidates BEFORE opening transaction
        catalog = load_configured_model_catalog(
            self.settings,
            db_entries=self.db.list_model_catalog_entries(),
        )
        # Account for SQLite pool ceilings when determining if candidate has a known ceiling
        pool_limits = {p["quota_pool_id"]: p for p in self.db.list_quota_pools()}

        selected: ModelCatalogEntry | None = None
        if model_id is not None:
            requested_entry = catalog.get(model_id.strip())
            has_pool_limit = False
            if requested_entry is not None and requested_entry.quota_pool_id in pool_limits:
                pr = pool_limits[requested_entry.quota_pool_id]
                has_pool_limit = any(pr.get(k) is not None for k in ("rpm_limit", "tpm_limit", "rpd_limit"))
            ok, rej_reason = is_model_eligible(
                requested_entry,
                operation=operation,
                requires_vision=requires_vision,
                requires_json=requires_json,
                estimated_input_tokens=est_tokens,
                allow_paid_models=self.settings.gemini_allow_paid_models,
                require_known_limits=(not has_pool_limit),
                allow_unknown_limits=eff_allow_unknown,
            )
            if not ok:
                raise QuotaRejectedError(
                    f"Model '{model_id}' rejected for reservation ({rej_reason}).",
                    reason=rej_reason or "ineligible_model",
                    error_category=("quota_exhausted" if rej_reason == "unknown_quota_limits" else "model_invalid"),
                    requires_manual_action=True,
                    model_id=model_id,
                )
            selected = requested_entry
        else:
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
                require_known_limits=True,
                allow_unknown_limits=eff_allow_unknown,
            )
            if not ranked:
                raise QuotaRejectedError(
                    f"No verified eligible free-tier Gemini model with configured limits available for operation '{operation}'.",
                    reason="no_eligible_model",
                    error_category="model_invalid",
                    requires_manual_action=True,
                )
            selected = ranked[0]

        assert selected is not None

        if selected.output_token_limit is not None:
            eff_out_allowance = min(eff_out_allowance, int(selected.output_token_limit))

        eff_require_post = bool(require_post_record or (post_id is not None))

        # 2. Automatic revision snapshotting & fail-closed post/dependency validation
        if post_id is None:
            if eff_require_post or expected_privacy_revision is not None or expected_evidence_revision is not None:
                raise StaleEvidenceMidRunError(
                    f"Post-bound reservation metadata supplied without primary post_id for {operation}.",
                    post_id=None,
                    operation=operation,
                    reason="post_missing",
                )
            if job_lease is not None:
                lease_post = getattr(job_lease, "post_id", None) if not isinstance(job_lease, dict) else job_lease.get("post_id")
                if lease_post:
                    raise StaleLeaseError(
                        f"Job lease belongs to post '{lease_post}', cannot create job-bound reservation without post_id."
                    )
            snap_priv_rev: int | None = None
            snap_ev_rev: int | None = None
        else:
            live_post = self.db.get_post(post_id)
            if live_post is None:
                raise StaleEvidenceMidRunError(
                    f"Required post record {post_id} missing prior to {operation} reservation.",
                    post_id=post_id,
                    operation=operation,
                    reason="post_missing",
                )
            live_priv_rev = int(live_post.get("privacy_revision") or 1)
            live_ev_rev = int(live_post.get("evidence_revision") or 1)
            snap_priv_rev = int(expected_privacy_revision) if expected_privacy_revision is not None else live_priv_rev
            snap_ev_rev = int(expected_evidence_revision) if expected_evidence_revision is not None else live_ev_rev

        all_dep_ids, dep_inputs_by_id = _normalize_dep_inputs(
            similar_post_ids,
            similar_post_dependencies,
            operation=operation,
            post_id=post_id,
        )
        canon_sim_deps: list[dict[str, Any]] = []
        for dep_id in all_dep_ids:
            supplied_list = dep_inputs_by_id.get(dep_id) or [{"post_id": dep_id}]
            deps_ok, bad_id, bad_reason = validate_similar_post_dependencies(self.db, self.settings, supplied_list)
            if not deps_ok:
                raise DependencyPrivacyRevokedError(
                    f"Related post dependency {bad_id} failed live authorization ({bad_reason}) prior to {operation}.",
                    post_id=post_id,
                    dependency_post_id=bad_id,
                    operation=operation,
                    reason=bad_reason or "similar_post_restricted",
                )
            sp_row = self.db.get_post(dep_id)
            if sp_row is None:
                raise DependencyPrivacyRevokedError(
                    f"Related post dependency {dep_id} missing prior to {operation}.",
                    post_id=post_id,
                    dependency_post_id=dep_id,
                    operation=operation,
                    reason="similar_post_missing",
                )
            canon_sim_deps.append(
                {
                    "post_id": dep_id,
                    "privacy_revision": int(sp_row.get("privacy_revision") or 1),
                    "evidence_revision": int(sp_row.get("evidence_revision") or 1),
                }
            )

        # Enforce existing containment, local-only, lease, privacy, dependency & evidence guards
        self._enforce_guards(
            operation=operation,
            model_id=selected.model_id,
            post_id=post_id,
            expected_privacy_revision=snap_priv_rev,
            expected_evidence_revision=snap_ev_rev,
            job_lease=job_lease,
            similar_post_ids=all_dep_ids,
            similar_post_dependencies=canon_sim_deps,
            require_post_record=eff_require_post,
            now_iso=now_iso,
        )

        expires_iso = (now_dt + timedelta(seconds=eff_ttl)).isoformat()
        job_id, claim_token, claim_gen = _extract_lease_tuple(job_lease)
        bound_sim_ids_json = json.dumps(all_dep_ids, ensure_ascii=True)
        bound_sim_deps_json = json.dumps(canon_sim_deps, sort_keys=True, ensure_ascii=True)
        _, bound_ctx_hash = build_canonical_reservation_context(
            provider=selected.provider,
            model_id=selected.model_id,
            requested_model_id=model_id,
            candidate_model_ids=candidate_model_ids,
            quota_pool_id=selected.quota_pool_id,
            project_scope=eff_proj,
            operation=operation,
            requires_vision=bool(requires_vision),
            requires_json=bool(requires_json),
            post_id=post_id,
            expected_privacy_revision=snap_priv_rev,
            expected_evidence_revision=snap_ev_rev,
            similar_post_ids=all_dep_ids,
            similar_post_dependencies=canon_sim_deps,
            require_post_record=eff_require_post,
            job_id=job_id,
            claim_token=claim_token,
            claim_generation=claim_gen,
            estimated_input_tokens=est_tokens,
            reserved_output_token_allowance=eff_out_allowance,
            allow_unknown_limits=eff_allow_unknown,
        )

        # 3. Validate and reserve ONLY selected candidate inside one short BEGIN IMMEDIATE transaction
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._expire_stale_reservations_conn(conn, now_iso=now_iso)

            if idempotency_key:
                existing = conn.execute(
                    "SELECT * FROM quota_reservations WHERE idempotency_key = ? LIMIT 1",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    ex = self._row_to_reservation(existing)
                    context_mismatch = (
                        not ex["bound_context_hash"]
                        or ex["bound_context_hash"] != bound_ctx_hash
                        or ex["bound_provider"] != selected.provider
                        or ex["bound_model_id"] != selected.model_id
                        or ex["bound_quota_pool_id"] != selected.quota_pool_id
                        or ex["bound_operation"] != operation
                        or ex["bound_requires_vision"] != bool(requires_vision)
                        or ex["bound_requires_json"] != bool(requires_json)
                        or ex["bound_allow_unknown_limits"] != bool(eff_allow_unknown)
                        or ex["bound_post_id"] != post_id
                        or ex["project_scope"] != eff_proj
                        or ex["estimated_input_tokens"] != est_tokens
                        or ex["reserved_output_token_allowance"] != eff_out_allowance
                        or ex["bound_expected_privacy_revision"] != snap_priv_rev
                        or ex["bound_expected_evidence_revision"] != snap_ev_rev
                        or ex["bound_require_post_record"] != eff_require_post
                        or ex["bound_job_id"] != job_id
                        or ex["bound_claim_token"] != claim_token
                        or ex["bound_claim_generation"] != claim_gen
                        or ex["bound_similar_post_ids"] != all_dep_ids
                        or ex["bound_similar_dependencies"] != canon_sim_deps
                    )
                    if context_mismatch:
                        raise QuotaRejectedError(
                            f"Idempotency key '{idempotency_key}' cannot be reused across an incompatible authorization or accounting context.",
                            reason="idempotency_key_context_mismatch",
                            error_category="reservation_invalid_state",
                        )
                    if ex["state"] == RESERVATION_STATE_CANCELLED:
                        raise QuotaRejectedError(
                            f"Idempotency key '{idempotency_key}' already belongs to a cancelled or expired reservation.",
                            reason="idempotency_key_cancelled",
                            error_category="reservation_invalid_state",
                        )
                    return ex

            quota_day_key, month_key = self._validate_capacity_and_cooldowns_conn(
                conn,
                selected,
                project_scope=eff_proj,
                est_input_tokens=est_tokens,
                est_output_allowance=eff_out_allowance,
                allow_unknown_limits=eff_allow_unknown,
                now_dt=now_dt,
                now_iso=now_iso,
            )

            res_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO quota_reservations (
                    reservation_id, idempotency_key, provider, model_id, quota_pool_id,
                    project_scope, operation, post_id, job_id, claim_token, claim_generation,
                    state, requests_reserved, estimated_input_tokens, reserved_output_token_allowance,
                    quota_day_key, month_key, counted_against_quota,
                    usage_ledger_recorded, provider_event_recorded,
                    bound_post_id, bound_provider, bound_quota_pool_id, bound_operation, bound_model_id,
                    bound_requires_vision, bound_requires_json, bound_allow_unknown_limits,
                    bound_expected_privacy_revision, bound_expected_evidence_revision,
                    bound_similar_post_ids_json, bound_similar_dependencies_json,
                    bound_require_post_record, bound_job_id, bound_claim_token, bound_claim_generation,
                    bound_context_hash, reserved_at, expires_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, 1, 0, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    res_id,
                    idempotency_key,
                    selected.provider,
                    selected.model_id,
                    selected.quota_pool_id,
                    eff_proj,
                    operation,
                    post_id,
                    job_id,
                    claim_token,
                    claim_gen,
                    RESERVATION_STATE_RESERVED,
                    est_tokens,
                    eff_out_allowance,
                    quota_day_key,
                    month_key,
                    post_id,
                    selected.provider,
                    selected.quota_pool_id,
                    operation,
                    selected.model_id,
                    1 if requires_vision else 0,
                    1 if requires_json else 0,
                    1 if eff_allow_unknown else 0,
                    snap_priv_rev,
                    snap_ev_rev,
                    bound_sim_ids_json,
                    bound_sim_deps_json,
                    1 if eff_require_post else 0,
                    job_id,
                    claim_token,
                    claim_gen,
                    bound_ctx_hash,
                    now_iso,
                    expires_iso,
                    now_iso,
                ),
            )
            row = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (res_id,)).fetchone()
            return self._row_to_reservation(row)

    def _cancel_undispatched_internal(
        self,
        reservation_id: str,
        *,
        reason: str,
        now_iso: str,
    ) -> None:
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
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

    def mark_dispatched(
        self,
        reservation_id: str,
        *,
        post_id: str | None = None,
        operation: str | None = None,
        model_id: str | None = None,
        requires_vision: bool | None = None,
        requires_json: bool | None = None,
        expected_privacy_revision: int | None = None,
        expected_evidence_revision: int | None = None,
        job_lease: Any = None,
        similar_post_ids: Sequence[str] | None = None,
        similar_post_dependencies: Sequence[dict[str, Any]] | None = None,
        require_post_record: bool | None = None,
        dispatch_timeout_seconds: float | None = None,
        now_utc: datetime | None = None,
        allow_unknown_limits: bool | None = None,
    ) -> dict[str, Any]:
        """
        Atomically transitions `reserved -> dispatched` immediately before outbound network I/O.
        - Rejects duplicate dispatch authorization cleanly.
        - Fails closed if a legacy or malformed reservation lacks complete bound authorization metadata.
        - Enforces immutable bound authorization context (omitted args cannot weaken original guards;
          mismatched post IDs, jobs, lease generations, capabilities, revisions, or dependencies are rejected).
        - Cancels stale reservations if provider, quota pool, capabilities, or verification changed before dispatch.
        - Revalidates active cooldowns, model eligibility, and dispatch-time quota windows (excluding
          the current reservation from duplicate capacity checks) without holding DB locks across HTTP.
        """
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        timeout_s = max(
            1.0,
            float(
                dispatch_timeout_seconds
                if dispatch_timeout_seconds is not None
                else self.settings.quota_reservation_ttl_seconds
            ),
        )
        new_expires_iso = (now_dt + timedelta(seconds=timeout_s)).isoformat()

        # Expire stale reservations first so expired undispatched tokens cannot be dispatched
        self.recover_orphaned_reservations(now_utc=now_dt)

        res = self.get_reservation(reservation_id)
        if res is None:
            raise ValueError(f"Unknown quota reservation '{reservation_id}'")
        if res["state"] != RESERVATION_STATE_RESERVED:
            raise QuotaRejectedError(
                f"Cannot dispatch reservation '{reservation_id}' from state '{res['state']}' (duplicate or invalid transition).",
                reason=f"invalid_state_{res['state']}",
                error_category="reservation_invalid_state",
            )

        # Reject and safely cancel legacy or incomplete undispatched reservations lacking bound metadata
        missing_bound_post_revs = (
            (res["bound_post_id"] is not None or res["bound_require_post_record"])
            and (
                res["bound_expected_privacy_revision"] is None
                or res["bound_expected_evidence_revision"] is None
            )
        )
        if (
            not res["bound_context_hash"]
            or not res["bound_provider"]
            or not res["bound_quota_pool_id"]
            or not res["bound_model_id"]
            or not res["bound_operation"]
            or missing_bound_post_revs
        ):
            self._cancel_undispatched_internal(
                reservation_id,
                reason="incomplete_bound_authorization_context",
                now_iso=now_iso,
            )
            raise QuotaRejectedError(
                f"Reservation '{reservation_id}' lacks complete bound authorization metadata and cannot be dispatched.",
                reason="incomplete_bound_authorization_context",
                error_category="reservation_invalid_state",
            )

        # Validate caller args do NOT conflict with bound context
        caller_jid, caller_tok, caller_gen = _extract_lease_tuple(job_lease)
        mismatch_reasons: list[str] = []
        if post_id is not None and post_id != res["bound_post_id"]:
            mismatch_reasons.append("post_id")
        if operation is not None and operation != res["bound_operation"]:
            mismatch_reasons.append("operation")
        if model_id is not None and model_id != res["bound_model_id"]:
            mismatch_reasons.append("model_id")
        if requires_vision is not None and bool(requires_vision) != res["bound_requires_vision"]:
            mismatch_reasons.append("requires_vision")
        if requires_json is not None and bool(requires_json) != res["bound_requires_json"]:
            mismatch_reasons.append("requires_json")
        if require_post_record is not None and bool(require_post_record) != res["bound_require_post_record"]:
            mismatch_reasons.append("require_post_record")
        if expected_privacy_revision is not None and (
            res["bound_expected_privacy_revision"] is None
            or int(expected_privacy_revision) != int(res["bound_expected_privacy_revision"])
        ):
            mismatch_reasons.append("expected_privacy_revision")
        if expected_evidence_revision is not None and (
            res["bound_expected_evidence_revision"] is None
            or int(expected_evidence_revision) != int(res["bound_expected_evidence_revision"])
        ):
            mismatch_reasons.append("expected_evidence_revision")
        if job_lease is not None:
            if res["bound_job_id"] is None:
                mismatch_reasons.append("job_lease")
            elif (
                caller_jid != res["bound_job_id"]
                or caller_tok != res["bound_claim_token"]
                or caller_gen != res["bound_claim_generation"]
            ):
                mismatch_reasons.append("job_lease")

        if similar_post_ids is not None:
            caller_sim_ids = sorted({str(x).strip() for x in similar_post_ids if str(x or "").strip()})
            if caller_sim_ids != sorted(res["bound_similar_post_ids"]):
                mismatch_reasons.append("similar_post_ids")

        if similar_post_dependencies is not None:
            try:
                _caller_dep_ids, caller_dep_map = _normalize_dep_inputs(
                    None,
                    similar_post_dependencies,
                    operation=res["bound_operation"],
                    post_id=res["bound_post_id"],
                )
            except DependencyPrivacyRevokedError:
                mismatch_reasons.append("similar_post_dependencies")
            else:
                bound_by_id = {
                    str(d.get("post_id") or ""): d
                    for d in res["bound_similar_dependencies"]
                    if isinstance(d, dict) and str(d.get("post_id") or "")
                }
                if set(caller_dep_map.keys()) != set(bound_by_id.keys()):
                    mismatch_reasons.append("similar_post_dependencies")
                else:
                    for did, supplied_list in caller_dep_map.items():
                        bdep = bound_by_id[did]
                        for sdep in supplied_list:
                            if (
                                sdep.get("privacy_revision") is not None
                                and int(sdep["privacy_revision"]) != int(bdep["privacy_revision"])
                            ) or (
                                sdep.get("evidence_revision") is not None
                                and int(sdep["evidence_revision"]) != int(bdep["evidence_revision"])
                            ):
                                mismatch_reasons.append("similar_post_dependencies")
                                break

        if mismatch_reasons:
            self._cancel_undispatched_internal(
                reservation_id,
                reason="authorization_context_mismatch",
                now_iso=now_iso,
            )
            raise QuotaRejectedError(
                f"Dispatch authorization context mismatch on reservation '{reservation_id}': {', '.join(dict.fromkeys(mismatch_reasons))}.",
                reason="authorization_context_mismatch",
                error_category="reservation_invalid_state",
            )

        # Always enforce ONLY the immutable bound context
        eff_post_id = res["bound_post_id"]
        eff_priv_rev = res["bound_expected_privacy_revision"]
        eff_ev_rev = res["bound_expected_evidence_revision"]
        eff_sim_ids = list(res["bound_similar_post_ids"])
        eff_sim_deps = list(res["bound_similar_dependencies"])
        eff_require_post = bool(res["bound_require_post_record"] or (eff_post_id is not None))
        eff_allow_unknown = (
            bool(allow_unknown_limits)
            if allow_unknown_limits is not None
            else bool(res["bound_allow_unknown_limits"] or self.settings.gemini_allow_unknown_quota_dispatch)
        )
        eff_lease = (
            {
                "job_id": res["bound_job_id"],
                "claim_token": res["bound_claim_token"],
                "claim_generation": res["bound_claim_generation"],
            }
            if res["bound_job_id"] is not None
            else None
        )

        try:
            self._enforce_guards(
                operation=res["bound_operation"],
                model_id=res["bound_model_id"],
                post_id=eff_post_id,
                expected_privacy_revision=eff_priv_rev,
                expected_evidence_revision=eff_ev_rev,
                job_lease=eff_lease,
                similar_post_ids=eff_sim_ids,
                similar_post_dependencies=eff_sim_deps,
                require_post_record=eff_require_post,
                now_iso=now_iso,
            )
        except Exception:
            self._cancel_undispatched_internal(
                reservation_id,
                reason="blocked_before_dispatch",
                now_iso=now_iso,
            )
            raise

        # Re-load catalog and atomically revalidate ALL dispatch authorization invariants
        # (fresh post-lock clock/expiry, manual pause, provider/pool/capabilities, job lease,
        # primary post + effective privacy, all bound related-post dependencies, cooldowns,
        # suspensions, and capacity) inside ONE BEGIN IMMEDIATE transaction using `conn`.
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            tx_now_dt = self.now_utc(now_utc)
            tx_now_iso = tx_now_dt.isoformat()
            tx_new_expires_iso = (tx_now_dt + timedelta(seconds=timeout_s)).isoformat()

            self._expire_stale_reservations_conn(conn, now_iso=tx_now_iso)
            row = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            if row is None:
                conn.commit()
                raise ValueError(f"Unknown quota reservation '{reservation_id}'")
            if row["state"] != RESERVATION_STATE_RESERVED:
                conn.commit()
                raise QuotaRejectedError(
                    f"Cannot dispatch reservation '{reservation_id}' from state '{row['state']}'.",
                    reason=f"invalid_state_{row['state']}",
                    error_category="reservation_invalid_state",
                )

            def _cancel_and_commit_tx(cancel_reason: str) -> None:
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
                        str(cancel_reason)[:120],
                        tx_now_iso,
                        tx_now_iso,
                        reservation_id,
                        RESERVATION_STATE_RESERVED,
                    ),
                )
                conn.commit()

            # Revalidate persisted manual pause state inside the write transaction
            ctrl_row = conn.execute(
                "SELECT analysis_paused, pause_reason, paused_at FROM worker_control_state WHERE id = 1"
            ).fetchone()
            if ctrl_row is not None and bool(ctrl_row["analysis_paused"]):
                _cancel_and_commit_tx("manually_paused")
                pause_reason = ctrl_row["pause_reason"] or "Paused by user"
                raise AnalysisDispatchBlockedError(
                    f"Analysis dispatch blocked (Analysis Paused): {pause_reason}",
                    state="manually_paused",
                    processing={
                        "state": "manually_paused",
                        "label": "Analysis Paused",
                        "dispatch_allowed": False,
                        "hard_override": False,
                        "reason": pause_reason,
                        "manual_paused": True,
                        "pause_reason": ctrl_row["pause_reason"],
                        "paused_at": ctrl_row["paused_at"],
                    },
                )

            cat_rows = [
                self.db._row_to_model_catalog_dict(cr)
                for cr in conn.execute("SELECT * FROM model_catalog ORDER BY priority_tier ASC, model_id ASC").fetchall()
            ]
            catalog = load_configured_model_catalog(self.settings, db_entries=cat_rows)
            entry = catalog.get(row["bound_model_id"])

            if entry is None:
                _cancel_and_commit_tx("unknown_model")
                raise QuotaRejectedError(
                    f"Model '{row['bound_model_id']}' is no longer present in catalog at dispatch.",
                    reason="unknown_model",
                    error_category="model_invalid",
                    requires_manual_action=True,
                    model_id=row["bound_model_id"],
                )

            if entry.provider != row["bound_provider"] or entry.provider != row["provider"]:
                _cancel_and_commit_tx("provider_reassigned")
                raise QuotaRejectedError(
                    f"Provider for model '{row['bound_model_id']}' changed from '{row['bound_provider']}' to '{entry.provider}' before dispatch; reserve again.",
                    reason="provider_reassigned",
                    error_category="reservation_invalid_state",
                    model_id=row["bound_model_id"],
                    quota_pool_id=entry.quota_pool_id,
                )

            if entry.quota_pool_id != row["bound_quota_pool_id"] or entry.quota_pool_id != row["quota_pool_id"]:
                _cancel_and_commit_tx("quota_pool_reassigned")
                raise QuotaRejectedError(
                    f"Quota pool for model '{row['bound_model_id']}' changed from '{row['bound_quota_pool_id']}' to '{entry.quota_pool_id}' before dispatch; reserve again.",
                    reason="quota_pool_reassigned",
                    error_category="reservation_invalid_state",
                    model_id=row["bound_model_id"],
                    quota_pool_id=entry.quota_pool_id,
                )

            pool_row = conn.execute(
                "SELECT rpm_limit, tpm_limit, rpd_limit FROM quota_pools WHERE quota_pool_id = ?",
                (entry.quota_pool_id,),
            ).fetchone()
            has_pool_limit = pool_row is not None and any(
                pool_row[k] is not None for k in ("rpm_limit", "tpm_limit", "rpd_limit")
            )
            ok, rej_reason = is_model_eligible(
                entry,
                operation=row["bound_operation"],
                requires_vision=bool(row["bound_requires_vision"]),
                requires_json=bool(row["bound_requires_json"]),
                estimated_input_tokens=int(row["estimated_input_tokens"]),
                allow_paid_models=self.settings.gemini_allow_paid_models,
                require_known_limits=(not has_pool_limit),
                allow_unknown_limits=eff_allow_unknown,
            )
            if not ok:
                _cancel_and_commit_tx(rej_reason or "model_ineligible_at_dispatch")
                raise QuotaRejectedError(
                    f"Model '{row['bound_model_id']}' is no longer eligible at dispatch ({rej_reason}).",
                    reason=rej_reason or "ineligible_model",
                    error_category="model_invalid",
                    requires_manual_action=True,
                    model_id=row["bound_model_id"],
                    quota_pool_id=entry.quota_pool_id,
                )

            # Revalidate bound job lease ownership (status, token, generation, lease expiry) on `conn`
            if row["bound_job_id"] is not None:
                locked_lease = {
                    "job_id": row["bound_job_id"],
                    "claim_token": row["bound_claim_token"],
                    "claim_generation": row["bound_claim_generation"],
                }
                if not self.db._verify_job_lease_conn(conn, locked_lease, now_iso=tx_now_iso):
                    _cancel_and_commit_tx("stale_lease")
                    raise StaleLeaseError(
                        f"Stale or expired lease blocked dispatch for reservation '{reservation_id}'."
                    )

            target_is_cloud = resolve_target_is_external_cloud(self.settings)
            op_low = str(row["bound_operation"] or "").strip().lower()
            is_search_op = op_low in ("web_search", "factcheck", "factcheck_pass", "factcheck_evaluation")
            pol = resolve_outbound_privacy_policy(self.settings)

            # Single-transaction primary post revision + effective privacy restriction recheck
            if row["bound_post_id"] is not None:
                p_row = conn.execute(
                    "SELECT * FROM posts WHERE id = ?",
                    (row["bound_post_id"],),
                ).fetchone()
                if p_row is None:
                    _cancel_and_commit_tx("post_missing")
                    raise StaleEvidenceMidRunError(
                        f"Required post record {row['bound_post_id']} missing prior to dispatch.",
                        post_id=row["bound_post_id"],
                        operation=row["bound_operation"],
                        reason="post_missing",
                    )
                live_post = self.db.row_to_post_dict(p_row, include_history=False)
                if int(live_post.get("privacy_revision") or 1) != int(row["bound_expected_privacy_revision"]):
                    _cancel_and_commit_tx("privacy_revision_changed")
                    raise PrivacyRevokedMidRunError(
                        f"Privacy revision changed for post {row['bound_post_id']} before dispatch.",
                        post_id=row["bound_post_id"],
                        operation=row["bound_operation"],
                        reason="privacy_revision_changed",
                    )
                if int(live_post.get("evidence_revision") or 1) != int(row["bound_expected_evidence_revision"]):
                    _cancel_and_commit_tx("evidence_revision_changed")
                    raise StaleEvidenceMidRunError(
                        f"Evidence revision changed for post {row['bound_post_id']} before dispatch.",
                        post_id=row["bound_post_id"],
                        operation=row["bound_operation"],
                        reason="evidence_revision_changed",
                    )
                live_class = classify_post_privacy(live_post, settings=self.settings)
                if live_class.private_post_restricted and (target_is_cloud or is_search_op):
                    _cancel_and_commit_tx("private_post_restricted")
                    raise PrivacyRevokedMidRunError(
                        f"Private post restriction active for post {row['bound_post_id']}; dispatch blocked.",
                        post_id=row["bound_post_id"],
                        operation=row["bound_operation"],
                        reason="private_post_restricted",
                    )
                if op_low in ("vision", "vision_description") and live_class.derived_media_evidence_restricted and (
                    target_is_cloud or live_class.sensitive_media_restricted or live_class.private_post_restricted
                ):
                    _cancel_and_commit_tx("derived_media_evidence_restricted")
                    raise PrivacyRevokedMidRunError(
                        f"Media privacy restriction active for post {row['bound_post_id']}; vision dispatch blocked.",
                        post_id=row["bound_post_id"],
                        operation=row["bound_operation"],
                        reason="derived_media_evidence_restricted",
                    )

            # Single-transaction related-post dependency existence, privacy, and revision revalidation
            locked_sim_deps = _json_loads_list(row["bound_similar_dependencies_json"])
            locked_sim_ids = _json_loads_list(row["bound_similar_post_ids_json"])
            checked_dep_ids: set[str] = set()
            for dep in locked_sim_deps:
                if not isinstance(dep, dict):
                    continue
                dep_id = str(dep.get("post_id") or "").strip()
                if not dep_id:
                    continue
                checked_dep_ids.add(dep_id)
                sp_row = conn.execute("SELECT * FROM posts WHERE id = ?", (dep_id,)).fetchone()
                if sp_row is None:
                    _cancel_and_commit_tx("similar_post_missing")
                    raise DependencyPrivacyRevokedError(
                        f"Related post dependency {dep_id} missing prior to dispatch.",
                        post_id=row["bound_post_id"],
                        dependency_post_id=dep_id,
                        operation=row["bound_operation"],
                        reason="similar_post_missing",
                    )
                sp_dict = self.db.row_to_post_dict(sp_row, include_history=False)
                if _is_similar_post_restricted_for_cloud(sp_dict, policy=pol):
                    _cancel_and_commit_tx("similar_post_restricted")
                    raise DependencyPrivacyRevokedError(
                        f"Related post dependency {dep_id} became privacy-restricted before dispatch.",
                        post_id=row["bound_post_id"],
                        dependency_post_id=dep_id,
                        operation=row["bound_operation"],
                        reason="similar_post_restricted",
                    )
                cur_sp_priv = int(sp_dict.get("privacy_revision") or 1)
                cur_sp_ev = int(sp_dict.get("evidence_revision") or 1)
                if dep.get("privacy_revision") is not None and cur_sp_priv != int(dep["privacy_revision"]):
                    _cancel_and_commit_tx("similar_post_privacy_changed")
                    raise DependencyPrivacyRevokedError(
                        f"Related post dependency {dep_id} privacy revision changed before dispatch.",
                        post_id=row["bound_post_id"],
                        dependency_post_id=dep_id,
                        operation=row["bound_operation"],
                        reason="similar_post_privacy_changed",
                    )
                if dep.get("evidence_revision") is not None and cur_sp_ev != int(dep["evidence_revision"]):
                    _cancel_and_commit_tx("similar_post_evidence_changed")
                    raise DependencyPrivacyRevokedError(
                        f"Related post dependency {dep_id} evidence revision changed before dispatch.",
                        post_id=row["bound_post_id"],
                        dependency_post_id=dep_id,
                        operation=row["bound_operation"],
                        reason="similar_post_evidence_changed",
                    )

            for raw_sp_id in locked_sim_ids:
                sp_id = str(raw_sp_id or "").strip()
                if not sp_id or sp_id in checked_dep_ids:
                    continue
                sp_row = conn.execute("SELECT * FROM posts WHERE id = ?", (sp_id,)).fetchone()
                if sp_row is None:
                    _cancel_and_commit_tx("similar_post_missing")
                    raise DependencyPrivacyRevokedError(
                        f"Related post dependency {sp_id} missing prior to dispatch.",
                        post_id=row["bound_post_id"],
                        dependency_post_id=sp_id,
                        operation=row["bound_operation"],
                        reason="similar_post_missing",
                    )
                sp_dict = self.db.row_to_post_dict(sp_row, include_history=False)
                if _is_similar_post_restricted_for_cloud(sp_dict, policy=pol):
                    _cancel_and_commit_tx("similar_post_restricted")
                    raise DependencyPrivacyRevokedError(
                        f"Related post dependency {sp_id} became privacy-restricted before dispatch.",
                        post_id=row["bound_post_id"],
                        dependency_post_id=sp_id,
                        operation=row["bound_operation"],
                        reason="similar_post_restricted",
                    )

            try:
                dispatch_day_key, dispatch_month_key = self._validate_capacity_and_cooldowns_conn(
                    conn,
                    entry,
                    project_scope=row["project_scope"],
                    est_input_tokens=int(row["estimated_input_tokens"]),
                    est_output_allowance=int(row["reserved_output_token_allowance"]),
                    allow_unknown_limits=eff_allow_unknown,
                    now_dt=tx_now_dt,
                    now_iso=tx_now_iso,
                    exclude_reservation_id=reservation_id,
                )
            except (QuotaRejectedError, BudgetExceededError) as exc:
                _cancel_and_commit_tx(
                    str(getattr(exc, "reason", None) or getattr(exc, "error_category", None) or "blocked_at_dispatch")
                )
                raise

            cur = conn.execute(
                """
                UPDATE quota_reservations
                SET state = ?,
                    dispatched_at = ?,
                    quota_day_key = ?,
                    month_key = ?,
                    expires_at = ?,
                    updated_at = ?
                WHERE reservation_id = ? AND state = ?
                """,
                (
                    RESERVATION_STATE_DISPATCHED,
                    tx_now_iso,
                    dispatch_day_key,
                    dispatch_month_key,
                    tx_new_expires_iso,
                    tx_now_iso,
                    reservation_id,
                    RESERVATION_STATE_RESERVED,
                ),
            )
            if cur.rowcount == 0:
                conn.commit()
                raise QuotaRejectedError(
                    f"Concurrent state change blocked dispatch of reservation '{reservation_id}'.",
                    reason="concurrent_dispatch_conflict",
                    error_category="reservation_invalid_state",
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
        now_iso = self.now_utc(now_utc).isoformat()
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown quota reservation '{reservation_id}'")
            if row["state"] == RESERVATION_STATE_CANCELLED:
                return self._row_to_reservation(row)
            if RESERVATION_STATE_CANCELLED not in PERMITTED_STATE_TRANSITIONS.get(row["state"], frozenset()):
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
        usage_provenance: str | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """
        Idempotently settles a `dispatched` or `unknown_outcome` reservation and records
        actual consumption ONCE in `usage_ledger`. Strictly rejects undispatched `reserved`,
        `cancelled`, or `failed` reservations.
        """
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown quota reservation '{reservation_id}'")
            cur_state = row["state"]
            if cur_state == RESERVATION_STATE_SETTLED:
                return self._row_to_reservation(row)
            if cur_state == RESERVATION_STATE_RESERVED:
                raise QuotaRejectedError(
                    f"Cannot settle undispatched reservation '{reservation_id}' (state='reserved'). Call mark_dispatched first.",
                    reason="cannot_settle_undispatched",
                    error_category="reservation_invalid_state",
                )
            if RESERVATION_STATE_SETTLED not in PERMITTED_STATE_TRANSITIONS.get(cur_state, frozenset()):
                raise QuotaRejectedError(
                    f"Cannot settle reservation '{reservation_id}' from state '{cur_state}'.",
                    reason=f"cannot_settle_{cur_state}",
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

            if usage_provenance is not None:
                prov = normalize_usage_provenance(usage_provenance)
            elif actual_total_tokens is not None and actual_input_tokens is not None and actual_output_tokens is not None:
                prov = "provider_reported"
            elif actual_total_tokens is not None or actual_input_tokens is not None or actual_output_tokens is not None:
                prov = "partially_estimated"
            else:
                prov = "estimated"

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
                    usage_provenance = ?,
                    counted_against_quota = 1,
                    usage_ledger_recorded = CASE WHEN ? = 1 THEN 1 ELSE usage_ledger_recorded END,
                    provider_event_recorded = CASE WHEN ? = 1 THEN 1 ELSE provider_event_recorded END,
                    settled_at = ?,
                    updated_at = ?
                WHERE reservation_id = ? AND state IN ('dispatched', 'unknown_outcome')
                """,
                (
                    RESERVATION_STATE_SETTLED,
                    in_tok,
                    out_tok,
                    tot_tok,
                    prov,
                    1 if should_write_ledger else 0,
                    1 if should_write_event else 0,
                    now_iso,
                    now_iso,
                    reservation_id,
                ),
            )

            if should_write_ledger:
                ledger_month = str(row["month_key"] or now_dt.strftime("%Y-%m"))
                ledger_day = now_dt.strftime("%Y-%m-%d")
                conn.execute(
                    """
                    INSERT INTO usage_ledger (
                        month_key, day_key, provider, model, requests_count, tokens_used, action_type, post_id, usage_provenance, created_at
                    ) VALUES (?, ?, ?, ?, 1, ?, 'llm_call', ?, ?, ?)
                    """,
                    (
                        ledger_month,
                        ledger_day,
                        row["provider"],
                        row["model_id"],
                        tot_tok,
                        row["post_id"],
                        prov,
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
                        used_fallback, sanitized_error, usage_provenance, created_at
                    ) VALUES (?, ?, ?, ?, 'success', ?, ?, ?, NULL, 200, NULL, 0, NULL, ?, ?)
                    """,
                    (
                        row["post_id"],
                        row["operation"],
                        row["provider"],
                        row["model_id"],
                        max(0, int(duration_ms)),
                        tot_tok,
                        est_in,
                        prov,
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
        preserving request & input-token consumption across rolling, daily, and monthly budgets).
        Strictly rejects undispatched `reserved`, `settled`, or `cancelled` reservations.
        """
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        safe_err = sanitize_error_message(
            error_message,
            [*secrets_to_redact, self.settings.gemini_api_key, self.settings.api_token],
        )[:300]

        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM quota_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown quota reservation '{reservation_id}'")
            cur_state = row["state"]
            if cur_state == RESERVATION_STATE_FAILED:
                return self._row_to_reservation(row)
            if cur_state == RESERVATION_STATE_RESERVED:
                raise QuotaRejectedError(
                    f"Cannot mark undispatched reservation '{reservation_id}' failed (state='reserved'). Use cancel_reservation instead.",
                    reason="cannot_fail_undispatched",
                    error_category="reservation_invalid_state",
                )
            if RESERVATION_STATE_FAILED not in PERMITTED_STATE_TRANSITIONS.get(cur_state, frozenset()):
                raise QuotaRejectedError(
                    f"Cannot mark reservation '{reservation_id}' failed from state '{cur_state}'.",
                    reason=f"cannot_fail_{cur_state}",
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
                WHERE reservation_id = ? AND state IN ('dispatched', 'unknown_outcome')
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
                outcome = (
                    "rate_limited"
                    if error_category in ("rate_limit", "daily_quota_exhausted", "quota_exhausted")
                    else "failed"
                )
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
                project_scope=out_res["project_scope"],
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
        project_scope: str | None = None,
        error_category: str,
        reason: str,
        retry_after_seconds: float | None = None,
        quota_scope: str = "unknown",
        quota_metric: str | None = None,
        now_utc: datetime | None = None,
        minimum_backoff_seconds: float = 15.0,
    ) -> dict[str, Any]:
        now_dt = self.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        clean_reason = (
            sanitize_error_message(reason, [self.settings.gemini_api_key, self.settings.api_token])[:300]
            or error_category
        )
        norm_scope = (quota_scope or "unknown").strip().lower()
        scope_unknown = norm_scope in ("unknown", "")
        eff_proj = (project_scope or self.settings.gemini_project_scope).strip() or "default"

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
            elif norm_scope == "project":
                cd_scope, target_key = "project", eff_proj
            else:
                cd_scope, target_key = "provider", provider
        else:
            default_wait = 60.0 if error_category in ("rate_limit", "service_overload", "unknown_quota") else 30.0
            eff_delay = max(
                float(minimum_backoff_seconds),
                float(retry_after_seconds if retry_after_seconds is not None else default_wait),
            )
            cooldown_until = (now_dt + timedelta(seconds=eff_delay)).isoformat()
            if norm_scope == "model_isolated":
                cd_scope, target_key = "model", model_id
            elif norm_scope == "pool":
                cd_scope, target_key = "pool", quota_pool_id
            elif norm_scope == "project":
                cd_scope, target_key = "project", eff_proj
            else:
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
