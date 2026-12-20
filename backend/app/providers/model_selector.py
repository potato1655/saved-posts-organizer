"""Dedicated capacity-aware Gemini model selection and read-only catalog observability."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

from app.config import Settings
from app.db import Database
from app.providers.model_catalog import (
    ModelCatalogEntry,
    is_model_eligible,
    load_configured_model_catalog,
    strictest_limit,
)
from app.providers.quota_ledger import TransactionalQuotaLedger, compute_quota_day_window


def parse_preferred_models(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",")]
    else:
        items = [str(part or "").strip() for part in raw]
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


@dataclass(frozen=True)
class ModelSelectionCandidate:
    entry: ModelCatalogEntry
    effective_ceilings: dict[str, int | None]
    usage: dict[str, int]
    available_rpm: int | None
    available_input_tpm: int | None
    available_rpd: int | None
    available_monthly_requests: int | None
    available_monthly_tokens: int | None
    blocking_cooldown: dict[str, Any] | None
    eligible: bool
    rejection_reason: str | None
    selection_reason: str | None
    retry_after_seconds: float | None = None
    requires_manual_action: bool = False
    error_category: str | None = None

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.entry.model_id,
            "display_name": self.entry.display_name,
            "provider": self.entry.provider,
            "quota_pool_id": self.entry.quota_pool_id,
            "verified": bool(self.entry.verified),
            "free_tier_eligible": bool(self.entry.free_tier_eligible),
            "is_paid_only": bool(self.entry.is_paid_only),
            "enabled": bool(self.entry.enabled),
            "priority_tier": int(self.entry.priority_tier),
            "config_source": self.entry.config_source,
            "verified_at": self.entry.verified_at,
            "capabilities": {
                "text": bool(self.entry.supports_text),
                "vision": bool(self.entry.supports_vision),
                "structured_json": bool(self.entry.supports_structured_json),
                "operations": list(self.entry.supported_operations or ()),
                "context_token_limit": self.entry.context_token_limit,
                "output_token_limit": self.entry.output_token_limit,
            },
            "configured_ceilings": {
                "rpm_limit": self.effective_ceilings["model_rpm"],
                "tpm_limit": self.effective_ceilings["model_tpm"],
                "rpd_limit": self.effective_ceilings["model_rpd"],
                "pool_rpm_limit": self.effective_ceilings["pool_rpm"],
                "pool_tpm_limit": self.effective_ceilings["pool_tpm"],
                "pool_rpd_limit": self.effective_ceilings["pool_rpd"],
                "project_rpm_limit": self.effective_ceilings["project_rpm"],
                "project_tpm_limit": self.effective_ceilings["project_tpm"],
                "project_rpd_limit": self.effective_ceilings["project_rpd"],
                "has_known_ceiling": bool(self.effective_ceilings["has_known_ceiling"]),
            },
            "local_estimated_usage": {
                "model_rpm": self.usage["model_rpm"],
                "model_input_tpm": self.usage["model_input_tpm"],
                "model_rpd": self.usage["model_rpd"],
                "pool_rpm": self.usage["pool_rpm"],
                "pool_input_tpm": self.usage["pool_input_tpm"],
                "pool_rpd": self.usage["pool_rpd"],
                "project_rpm": self.usage["project_rpm"],
                "project_input_tpm": self.usage["project_input_tpm"],
                "project_rpd": self.usage["project_rpd"],
                "monthly_requests": self.usage["monthly_requests"],
                "monthly_tokens": self.usage["monthly_tokens"],
            },
            "estimated_available_capacity": {
                "rpm": self.available_rpm,
                "input_tpm": self.available_input_tpm,
                "rpd": self.available_rpd,
                "monthly_requests": self.available_monthly_requests,
                "monthly_tokens": self.available_monthly_tokens,
                "note": "Locally calculated from user-configured ceilings minus recorded usage; unset limits are null (never invented).",
            },
            "cooldown": self.blocking_cooldown,
            "eligible": bool(self.eligible),
            "rejection_reason": self.rejection_reason,
            "selection_reason": self.selection_reason,
            "retry_after_seconds": self.retry_after_seconds,
            "requires_manual_action": bool(self.requires_manual_action),
        }


@dataclass(frozen=True)
class ModelSelectionResult:
    selected: ModelSelectionCandidate | None
    ranked_candidates: list[ModelSelectionCandidate]
    all_candidates: list[ModelSelectionCandidate]
    earliest_retry_after: float | None
    next_eligible_at: str | None
    requires_manual_action: bool
    error_category: str
    summary_reason: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "selected_model": self.selected.entry.model_id if self.selected else None,
            "selected_pool": self.selected.entry.quota_pool_id if self.selected else None,
            "selection_reason": self.selected.selection_reason if self.selected else self.summary_reason,
            "eligible_count": len(self.ranked_candidates),
            "earliest_retry_after_seconds": self.earliest_retry_after,
            "next_eligible_at": self.next_eligible_at,
            "requires_manual_action": bool(self.requires_manual_action),
            "error_category": self.error_category,
            "summary_reason": self.summary_reason,
        }


def _remaining_or_none(limit: int | None, used: int) -> int | None:
    if limit is None:
        return None
    return max(0, int(limit) - int(used))


def _cooldown_remaining_seconds(cooldown: dict[str, Any], now_dt: datetime) -> float | None:
    until_raw = cooldown.get("cooldown_until") or cooldown.get("suspended_until")
    if until_raw:
        try:
            rem = (datetime.fromisoformat(str(until_raw)) - now_dt).total_seconds()
            return max(1.0, rem)
        except ValueError:
            pass
    ra = cooldown.get("retry_after_seconds")
    if ra is not None:
        return max(1.0, float(ra))
    return None


class ModelSelector:
    """
    Ranks eligible Gemini models against capabilities, explicit free-tier verification,
    shared pool / project / model ceilings, monthly application budgets, and active cooldowns.
    Never performs live network calls or invents quota limits.
    """

    def __init__(self, db: Database, settings: Settings, ledger: TransactionalQuotaLedger) -> None:
        self.db = db
        self.settings = settings
        self.ledger = ledger

    def _effective_ceilings(
        self,
        entry: ModelCatalogEntry,
        pool_map: dict[str, dict[str, Any]],
    ) -> dict[str, int | None]:
        pool_row = pool_map.get(entry.quota_pool_id) or {}
        proj_rpm = strictest_limit(self.settings.gemini_project_rpm_limit, self.settings.gemini_rpm_limit)
        proj_tpm = strictest_limit(self.settings.gemini_project_tpm_limit, self.settings.gemini_tpm_limit)
        proj_rpd = strictest_limit(self.settings.gemini_project_rpd_limit, self.settings.gemini_rpd_limit)

        eff_pool_rpm = strictest_limit(pool_row.get("rpm_limit"), proj_rpm)
        eff_pool_tpm = strictest_limit(pool_row.get("tpm_limit"), proj_tpm)
        eff_pool_rpd = strictest_limit(pool_row.get("rpd_limit"), proj_rpd)

        eff_model_rpm = strictest_limit(entry.rpm_limit, eff_pool_rpm)
        eff_model_tpm = strictest_limit(entry.tpm_limit, eff_pool_tpm)
        eff_model_rpd = strictest_limit(entry.rpd_limit, eff_pool_rpd)

        return {
            "project_rpm": proj_rpm,
            "project_tpm": proj_tpm,
            "project_rpd": proj_rpd,
            "pool_rpm": eff_pool_rpm,
            "pool_tpm": eff_pool_tpm,
            "pool_rpd": eff_pool_rpd,
            "model_rpm": eff_model_rpm,
            "model_tpm": eff_model_tpm,
            "model_rpd": eff_model_rpd,
            "has_known_ceiling": any(v is not None for v in (eff_model_rpm, eff_model_tpm, eff_model_rpd)),
        }

    @staticmethod
    def _find_blocking_cooldown(
        entry: ModelCatalogEntry,
        *,
        project_scope: str,
        cooldowns: Sequence[dict[str, Any]],
        suspensions: Sequence[dict[str, Any]],
    ) -> dict[str, Any] | None:
        for cd in cooldowns:
            if str(cd.get("provider") or "").lower() != entry.provider.lower():
                continue
            scope = str(cd.get("scope") or "")
            tk = str(cd.get("target_key") or "")
            if (
                (scope == "provider" and tk == entry.provider)
                or (scope == "project" and tk == project_scope)
                or (scope == "pool" and tk == entry.quota_pool_id)
                or (scope == "model" and tk == entry.model_id)
            ):
                return cd
        for susp in suspensions:
            if str(susp.get("provider") or "").lower() != entry.provider.lower():
                continue
            scope = str(susp.get("scope") or "provider")
            model_val = str(susp.get("model") or "")
            if scope == "provider" or (scope == "model" and model_val == entry.model_id):
                return {
                    "scope": scope,
                    "target_key": model_val if scope == "model" else entry.provider,
                    "provider": entry.provider,
                    "error_category": susp.get("error_category"),
                    "reason": susp.get("reason"),
                    "retry_after_seconds": susp.get("retry_after_seconds"),
                    "cooldown_until": susp.get("suspended_until"),
                    "requires_manual_action": bool(susp.get("requires_manual_action")),
                    "quota_scope_unknown": False,
                }
        return None

    def select_candidates(
        self,
        *,
        operation: str = "llm_call",
        requires_vision: bool = False,
        requires_json: bool = False,
        estimated_input_tokens: int = 0,
        estimated_output_tokens: int | None = None,
        preferred_model_ids: Sequence[str] | None = None,
        exclude_model_ids: Sequence[str] = (),
        exclude_pool_ids: Sequence[str] = (),
        project_scope: str | None = None,
        now_utc: datetime | None = None,
        read_only: bool = False,
    ) -> ModelSelectionResult:
        now_dt = self.ledger.now_utc(now_utc)
        now_iso = now_dt.isoformat()
        eff_proj = (project_scope or self.settings.gemini_project_scope).strip() or "default"
        eff_in = max(0, int(estimated_input_tokens))
        eff_out = (
            max(0, int(estimated_output_tokens))
            if estimated_output_tokens is not None
            else max(0, int(self.settings.gemini_default_output_token_allowance))
        )
        preferred = (
            parse_preferred_models(preferred_model_ids)
            if preferred_model_ids is not None
            else parse_preferred_models(self.settings.gemini_preferred_models)
        )
        preferred_rank = {mid: idx for idx, mid in enumerate(preferred)}
        excl_models = {str(m).strip() for m in exclude_model_ids if str(m or "").strip()}
        excl_pools = {str(p).strip() for p in exclude_pool_ids if str(p or "").strip()}

        catalog = load_configured_model_catalog(
            self.settings,
            db_entries=self.db.list_model_catalog_entries(),
        )
        pool_map = {p["quota_pool_id"]: p for p in self.db.list_quota_pools()}
        cooldowns = self.ledger.list_active_cooldowns(now_utc=now_dt, read_only=read_only)
        suspensions = self.db.list_active_provider_suspensions(now_iso=now_iso, read_only=read_only)
        _day_key, _day_start, next_reset_utc = compute_quota_day_window(
            now_dt, self.settings.gemini_quota_reset_timezone
        )
        until_daily_reset = max(60.0, (next_reset_utc - now_dt).total_seconds())

        all_candidates: list[ModelSelectionCandidate] = []
        eligible_candidates: list[ModelSelectionCandidate] = []

        for entry in catalog.values():
            if entry.provider != "gemini":
                continue
            ceilings = self._effective_ceilings(entry, pool_map)
            usage = self.ledger.get_usage_snapshot(
                model_id=entry.model_id,
                quota_pool_id=entry.quota_pool_id,
                project_scope=eff_proj,
                now_utc=now_dt,
                read_only=read_only,
            )
            eff_out_lim = min(eff_out, int(entry.output_token_limit)) if entry.output_token_limit is not None else eff_out
            avail_rpm = _remaining_or_none(ceilings["model_rpm"], usage["model_rpm"])
            avail_pool_rpm = _remaining_or_none(ceilings["pool_rpm"], usage["pool_rpm"])
            avail_proj_rpm = _remaining_or_none(ceilings["project_rpm"], usage["project_rpm"])
            eff_avail_rpm = min(v for v in (avail_rpm, avail_pool_rpm, avail_proj_rpm) if v is not None) if any(
                v is not None for v in (avail_rpm, avail_pool_rpm, avail_proj_rpm)
            ) else None

            avail_tpm_m = _remaining_or_none(ceilings["model_tpm"], usage["model_input_tpm"])
            avail_tpm_p = _remaining_or_none(ceilings["pool_tpm"], usage["pool_input_tpm"])
            avail_tpm_pr = _remaining_or_none(ceilings["project_tpm"], usage["project_input_tpm"])
            eff_avail_tpm = min(v for v in (avail_tpm_m, avail_tpm_p, avail_tpm_pr) if v is not None) if any(
                v is not None for v in (avail_tpm_m, avail_tpm_p, avail_tpm_pr)
            ) else None

            avail_rpd_m = _remaining_or_none(ceilings["model_rpd"], usage["model_rpd"])
            avail_rpd_p = _remaining_or_none(ceilings["pool_rpd"], usage["pool_rpd"])
            avail_rpd_pr = _remaining_or_none(ceilings["project_rpd"], usage["project_rpd"])
            eff_avail_rpd = min(v for v in (avail_rpd_m, avail_rpd_p, avail_rpd_pr) if v is not None) if any(
                v is not None for v in (avail_rpd_m, avail_rpd_p, avail_rpd_pr)
            ) else None

            avail_m_req = max(0, int(self.settings.monthly_request_budget) - int(usage["monthly_requests"]))
            avail_m_tok = max(0, int(self.settings.monthly_token_budget) - int(usage["monthly_tokens"]))

            blocking_cd = self._find_blocking_cooldown(
                entry,
                project_scope=eff_proj,
                cooldowns=cooldowns,
                suspensions=suspensions,
            )

            # Evaluate eligibility & capacity in deterministic order
            rej_reason: str | None = None
            err_cat: str | None = None
            retry_after: float | None = None
            req_manual = False

            has_pool_or_proj_limit = any(
                ceilings[k] is not None
                for k in ("pool_rpm", "pool_tpm", "pool_rpd", "project_rpm", "project_tpm", "project_rpd")
            )
            ok, base_reason = is_model_eligible(
                entry,
                operation=operation,
                requires_vision=requires_vision,
                requires_json=requires_json,
                estimated_input_tokens=eff_in,
                allow_paid_models=self.settings.gemini_allow_paid_models,
                require_known_limits=(not has_pool_or_proj_limit),
                allow_unknown_limits=self.settings.gemini_allow_unknown_quota_dispatch,
            )
            if not ok:
                rej_reason = base_reason or "ineligible_model"
                err_cat = "quota_exhausted" if rej_reason == "unknown_quota_limits" else "model_invalid"
                req_manual = True
            elif entry.model_id in excl_models:
                rej_reason = "already_attempted"
                err_cat = "model_exhausted"
            elif entry.quota_pool_id in excl_pools:
                rej_reason = "pool_exhausted_this_request"
                err_cat = "quota_exhausted"
            elif blocking_cd is not None:
                scope = str(blocking_cd.get("scope") or "provider")
                rej_reason = f"cooldown_{scope}"
                err_cat = str(blocking_cd.get("error_category") or "rate_limit")
                req_manual = bool(blocking_cd.get("requires_manual_action"))
                retry_after = None if req_manual else (_cooldown_remaining_seconds(blocking_cd, now_dt) or 60.0)
            elif usage["monthly_requests"] + 1 > int(self.settings.monthly_request_budget):
                rej_reason = "monthly_request_budget_exceeded"
                err_cat = "budget_exceeded"
                retry_after = 3600.0
            elif usage["monthly_tokens"] + eff_in + eff_out_lim > int(self.settings.monthly_token_budget):
                rej_reason = "monthly_token_budget_exceeded"
                err_cat = "budget_exceeded"
                retry_after = 3600.0
            elif eff_avail_rpm is not None and eff_avail_rpm < 1:
                rej_reason = "rpm_limit_exceeded"
                err_cat = "rate_limit"
                retry_after = 60.0
            elif eff_avail_tpm is not None and eff_in > eff_avail_tpm:
                rej_reason = "tpm_limit_exceeded"
                err_cat = "rate_limit"
                retry_after = 60.0
            elif eff_avail_rpd is not None and eff_avail_rpd < 1:
                rej_reason = "rpd_limit_exceeded"
                err_cat = "daily_quota_exhausted"
                retry_after = until_daily_reset
            elif not ceilings["has_known_ceiling"] and usage["project_inflight"] >= int(
                self.settings.gemini_unknown_quota_max_inflight
            ):
                rej_reason = "unknown_quota_inflight_limit"
                err_cat = "rate_limit"
                retry_after = 30.0

            is_elig = rej_reason is None
            sel_reason: str | None = None
            if is_elig:
                if entry.model_id in preferred_rank:
                    sel_reason = f"preferred_rank_{preferred_rank[entry.model_id] + 1}_eligible"
                else:
                    sel_reason = f"priority_tier_{entry.priority_tier}_eligible"

            cand = ModelSelectionCandidate(
                entry=entry,
                effective_ceilings=ceilings,
                usage=usage,
                available_rpm=eff_avail_rpm,
                available_input_tpm=eff_avail_tpm,
                available_rpd=eff_avail_rpd,
                available_monthly_requests=avail_m_req,
                available_monthly_tokens=avail_m_tok,
                blocking_cooldown=blocking_cd,
                eligible=is_elig,
                rejection_reason=rej_reason,
                selection_reason=sel_reason,
                retry_after_seconds=retry_after,
                requires_manual_action=req_manual,
                error_category=err_cat,
            )
            all_candidates.append(cand)
            if is_elig:
                eligible_candidates.append(cand)

        eligible_candidates.sort(
            key=lambda c: (
                0 if c.entry.model_id in preferred_rank else 1,
                preferred_rank.get(c.entry.model_id, 10_000),
                c.entry.priority_tier,
                c.entry.model_id,
            )
        )
        all_candidates.sort(
            key=lambda c: (
                0 if c.eligible else 1,
                0 if c.entry.model_id in preferred_rank else 1,
                preferred_rank.get(c.entry.model_id, 10_000),
                c.entry.priority_tier,
                c.entry.model_id,
            )
        )

        if eligible_candidates:
            top = eligible_candidates[0]
            return ModelSelectionResult(
                selected=top,
                ranked_candidates=eligible_candidates,
                all_candidates=all_candidates,
                earliest_retry_after=None,
                next_eligible_at=None,
                requires_manual_action=False,
                error_category="none",
                summary_reason=top.selection_reason or "eligible",
            )

        # No eligible candidates: classify honestly without inventing retry times
        provider_or_project_cd = next(
            (c for c in all_candidates if c.rejection_reason in ("cooldown_provider", "cooldown_project")),
            None,
        )
        if provider_or_project_cd is not None:
            cd_ra = provider_or_project_cd.retry_after_seconds
            return ModelSelectionResult(
                selected=None,
                ranked_candidates=[],
                all_candidates=all_candidates,
                earliest_retry_after=cd_ra,
                next_eligible_at=(
                    (now_dt + timedelta(seconds=cd_ra)).isoformat() if cd_ra is not None else None
                ),
                requires_manual_action=provider_or_project_cd.requires_manual_action,
                error_category=provider_or_project_cd.error_category or "rate_limit",
                summary_reason=provider_or_project_cd.rejection_reason or "cooldown_provider",
            )

        budget_hit = next(
            (c for c in all_candidates if c.error_category == "budget_exceeded"),
            None,
        )
        if budget_hit is not None:
            ra = budget_hit.retry_after_seconds or 3600.0
            return ModelSelectionResult(
                selected=None,
                ranked_candidates=[],
                all_candidates=all_candidates,
                earliest_retry_after=ra,
                next_eligible_at=(now_dt + timedelta(seconds=ra)).isoformat(),
                requires_manual_action=False,
                error_category="budget_exceeded",
                summary_reason=budget_hit.rejection_reason or "budget_exceeded",
            )

        timed_waits = [c for c in all_candidates if c.retry_after_seconds is not None and not c.requires_manual_action]
        if timed_waits:
            best_wait = min(timed_waits, key=lambda c: float(c.retry_after_seconds or 0.0))
            ra = float(best_wait.retry_after_seconds or 60.0)
            return ModelSelectionResult(
                selected=None,
                ranked_candidates=[],
                all_candidates=all_candidates,
                earliest_retry_after=ra,
                next_eligible_at=(now_dt + timedelta(seconds=ra)).isoformat(),
                requires_manual_action=False,
                error_category=best_wait.error_category or "rate_limit",
                summary_reason=best_wait.rejection_reason or "quota_exhausted",
            )

        return ModelSelectionResult(
            selected=None,
            ranked_candidates=[],
            all_candidates=all_candidates,
            earliest_retry_after=None,
            next_eligible_at=None,
            requires_manual_action=True,
            error_category="no_eligible_model",
            summary_reason=(
                all_candidates[0].rejection_reason
                if all_candidates and all_candidates[0].rejection_reason
                else "no_verified_eligible_model"
            ),
        )

    def build_catalog_status_snapshot(
        self,
        *,
        last_selection: dict[str, Any] | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Read-only dashboard snapshot distinguishing configured limits, local estimates, and cooldowns."""
        now_dt = self.ledger.now_utc(now_utc)
        res = self.select_candidates(operation="llm_call", now_utc=now_dt, read_only=True)
        cooldowns = self.ledger.list_active_cooldowns(now_utc=now_dt, read_only=True)
        next_eligible = res.next_eligible_at
        if next_eligible is None and cooldowns:
            timed = [c for c in cooldowns if c.get("cooldown_until") and not c.get("requires_manual_action")]
            if timed:
                next_eligible = min(str(c["cooldown_until"]) for c in timed)

        return {
            "enabled": bool(self.settings.gemini_adaptive_routing_enabled),
            "mode_label": "Enabled" if self.settings.gemini_adaptive_routing_enabled else "Disabled (default)",
            "max_model_attempts": int(self.settings.gemini_adaptive_max_model_attempts),
            "allow_paid_models": bool(self.settings.gemini_allow_paid_models),
            "allow_unknown_quota_dispatch": bool(self.settings.gemini_allow_unknown_quota_dispatch),
            "preferred_models": list(parse_preferred_models(self.settings.gemini_preferred_models)),
            "project_scope": self.settings.gemini_project_scope,
            "quota_reset_timezone": self.settings.gemini_quota_reset_timezone,
            "current_selection": last_selection or res.to_summary_dict(),
            "next_eligible_at": next_eligible,
            "requires_manual_action": bool(res.requires_manual_action),
            "verified_models_count": sum(1 for c in res.all_candidates if c.entry.verified),
            "unverified_models_count": sum(1 for c in res.all_candidates if not c.entry.verified),
            "eligible_models_count": len(res.ranked_candidates),
            "active_cooldowns": cooldowns,
            "models": [c.to_status_dict() for c in res.all_candidates],
            "estimate_disclaimer": (
                "All usage and available-capacity figures are locally calculated from recorded calls "
                "and user-configured ceilings. Actual provider-reported remaining quota is not available offline."
            ),
        }
