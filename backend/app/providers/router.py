"""Provider router: Gemini primary -> Ollama fallback, with 429/budget/telemetry awareness."""

from __future__ import annotations

from datetime import datetime
import inspect
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from app.budget import ensure_llm_budget
from app.config import Settings
from app.containment import AnalysisDispatchBlockedError, ensure_analysis_dispatch_allowed
from app.db import Database, StaleLeaseError
from app.logging_setup import get_stage_logger
from app.privacy import (
    DependencyPrivacyRevokedError,
    PrivacyRevokedMidRunError,
    StaleEvidenceMidRunError,
    ensure_outbound_dispatch_authorized,
)
from app.providers.base import (
    BudgetExceededError,
    LLMProvider,
    LLMResponse,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
    classify_provider_exception,
    classify_provider_failure,
    estimate_input_tokens,
    sanitize_error_message,
)
from app.providers.gemini import GeminiProvider
from app.providers.mock import MockProvider
from app.providers.model_selector import ModelSelector
from app.providers.ollama import OllamaProvider, validate_local_ollama_url
from app.providers.quota_ledger import QuotaRejectedError, TransactionalQuotaLedger


class ProviderRouter:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        *,
        gemini: LLMProvider | None = None,
        ollama: LLMProvider | None = None,
        mock: LLMProvider | None = None,
        quota_ledger: TransactionalQuotaLedger | None = None,
        model_selector: ModelSelector | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.gemini = gemini or GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
        )
        self.ollama = ollama or OllamaProvider(
            base_url=settings.ollama_base_url,
            vision_model=settings.ollama_model,
            text_model=settings.ollama_text_model,
            local_only_mode=settings.local_only_mode,
        )
        self.mock = mock or MockProvider()
        self.quota_ledger = quota_ledger or TransactionalQuotaLedger(db, settings, clock=clock)
        self.model_selector = model_selector or ModelSelector(db, settings, self.quota_ledger)
        self.last_selection: dict[str, Any] | None = None

    def _default_model_id(self, provider_obj: LLMProvider, image_paths: list[Path] | None) -> str:
        if provider_obj is self.ollama:
            if image_paths:
                return str(getattr(provider_obj, "vision_model", self.settings.ollama_model))
            return str(getattr(provider_obj, "text_model", self.settings.ollama_text_model))
        if provider_obj is self.gemini:
            return str(getattr(provider_obj, "model", self.settings.gemini_model))
        return str(getattr(provider_obj, "model", getattr(provider_obj, "name", "mock")))

    def _safe_error(self, exc: Exception) -> str:
        return sanitize_error_message(
            str(exc),
            [self.settings.gemini_api_key, self.settings.api_token],
        )

    def _call_and_record(
        self,
        provider_obj: LLMProvider,
        prompt: str,
        *,
        post_id: str | None,
        operation: str,
        system_prompt: str | None,
        image_paths: list[Path] | None,
        expect_json: bool,
        temperature: float,
        estimated_tokens: int,
        used_fallback: bool,
        expected_privacy_revision: int | None = None,
        expected_evidence_revision: int | None = None,
        job_lease: Any = None,
        similar_post_ids: Sequence[str] = (),
        similar_post_dependencies: Sequence[dict[str, Any]] = (),
        require_post_record: bool = False,
        preflight_check: Callable[[], None] | None = None,
    ) -> LLMResponse:
        provider_name = getattr(provider_obj, "name", "unknown")
        model_id = self._default_model_id(provider_obj, image_paths)
        started = time.monotonic()
        try:
            if preflight_check is not None:
                preflight_check()

            gen_kwargs: dict = {
                "system_prompt": system_prompt,
                "image_paths": image_paths,
                "expect_json": expect_json,
                "temperature": temperature,
            }
            if preflight_check is not None:
                try:
                    sig = inspect.signature(provider_obj.generate)
                    if "preflight_check" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        gen_kwargs["preflight_check"] = preflight_check
                except (TypeError, ValueError):
                    pass

            resp = provider_obj.generate(prompt, **gen_kwargs)
            elapsed_ms = int((time.monotonic() - started) * 1000)
            self.db.record_usage(
                resp.provider,
                resp.model,
                tokens_used=resp.tokens_used,
                post_id=post_id,
                usage_provenance=getattr(resp, "usage_provenance", "unknown"),
            )
            self.db.record_provider_event(
                post_id=post_id,
                operation=operation,
                provider=resp.provider,
                model_id=resp.model,
                outcome="success",
                duration_ms=elapsed_ms,
                actual_tokens=resp.tokens_used,
                estimated_input_tokens=estimated_tokens,
                used_fallback=used_fallback,
                usage_provenance=getattr(resp, "usage_provenance", "unknown"),
            )
            if provider_name == "gemini" and (
                post_id
                or similar_post_ids
                or similar_post_dependencies
                or job_lease is not None
                or expected_evidence_revision is not None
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
            return resp
        except (PrivacyRevokedMidRunError, StaleEvidenceMidRunError, StaleLeaseError) as exc:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            err_cat = (
                "stale_lease"
                if isinstance(exc, StaleLeaseError)
                else getattr(exc, "error_category", None) or "privacy_revoked"
            )
            self.db.record_provider_event(
                post_id=post_id,
                operation=operation,
                provider=provider_name,
                model_id=model_id,
                outcome="blocked",
                duration_ms=elapsed_ms,
                actual_tokens=0,
                estimated_input_tokens=estimated_tokens,
                error_category=err_cat,
                used_fallback=used_fallback,
                sanitized_error=self._safe_error(exc),
            )
            raise
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            category, http_status, retry_after = classify_provider_exception(exc)
            outcome = "rate_limited" if isinstance(exc, RateLimitError) else (
                "unavailable" if isinstance(exc, ProviderUnavailableError) else "failed"
            )
            safe_err = self._safe_error(exc)
            self.db.record_provider_event(
                post_id=post_id,
                operation=operation,
                provider=provider_name,
                model_id=model_id,
                outcome=outcome,
                duration_ms=elapsed_ms,
                actual_tokens=0,
                estimated_input_tokens=estimated_tokens,
                error_category=category,
                http_status=http_status,
                retry_after_seconds=retry_after,
                used_fallback=used_fallback,
                sanitized_error=safe_err,
            )
            failure = classify_provider_failure(exc)
            suspends = bool(failure["suspends_provider"])
            if provider_name == "mock" and category not in (
                "daily_quota_exhausted",
                "quota_exhausted",
                "auth_error",
                "billing_or_permission",
                "model_invalid",
            ):
                suspends = False
            # Persist suspension when primary fails without automatic Ollama fallback
            auto_with_fallback = (
                self.settings.llm_provider.lower().strip() == "auto"
                and self.settings.ollama_fallback_enabled
                and self.settings.ollama_enabled
                and not used_fallback
                and provider_name == "gemini"
            )
            if suspends and not auto_with_fallback:
                from datetime import datetime, timedelta, timezone

                delay = failure["retry_after_seconds"] or 60.0
                suspended_until = (
                    None
                    if failure["requires_manual_action"]
                    else (datetime.now(timezone.utc) + timedelta(seconds=max(1.0, float(delay)))).isoformat()
                )
                self.db.upsert_provider_suspension(
                    provider=provider_name,
                    scope=str(failure["scope"] or "provider"),
                    model=model_id if failure["scope"] == "model" else "",
                    error_category=category,
                    reason=safe_err,
                    retry_after_seconds=retry_after,
                    suspended_until=suspended_until,
                    requires_manual_action=bool(failure["requires_manual_action"]),
                )
            raise

    @staticmethod
    def _classify_adaptive_quota_scope(
        exc: Exception,
        category: str,
        *,
        pool_model_count: int = 1,
    ) -> str:
        """
        Order-independent quota violation aggregator.
        Returns `'model_isolated'` ONLY when every structured violation explicitly indicates
        isolated per-model scope AND the failing model does not share its configured quota pool.
        Mixed, project-wide, shared, unknown, or ambiguous violations fail closed to `'provider'` / `'unknown'` / `'pool'`.
        """
        if category in ("auth_error", "billing_or_permission", "service_overload", "timeout_or_network"):
            return "provider"
        if category == "model_invalid":
            return "model_isolated"
        if category in ("daily_quota_exhausted", "rate_limit", "quota_exhausted"):
            raw_metrics = getattr(exc, "quota_metrics", None)
            metrics: list[str] = []
            if raw_metrics:
                metrics = [str(m).strip() for m in raw_metrics if str(m or "").strip()]
            elif getattr(exc, "quota_metric", None):
                m_single = str(getattr(exc, "quota_metric")).strip()
                if m_single:
                    metrics = [m_single]

            if not metrics:
                return "unknown"

            has_provider_scope = False
            has_unknown_metric = False
            for m in metrics:
                ml = m.lower()
                if (
                    "perproject" in ml
                    or "per_project" in ml
                    or "perpool" in ml
                    or "per_pool" in ml
                    or "shared" in ml
                ):
                    has_provider_scope = True
                elif "permodel" in ml or "per_model" in ml:
                    continue
                else:
                    has_unknown_metric = True

            if has_provider_scope:
                return "provider"
            if has_unknown_metric:
                return "unknown"
            # All violations explicitly indicated PerModel; only isolated if pool is not shared
            if int(pool_model_count) > 1:
                return "pool"
            return "model_isolated"
        return "provider"

    def _generate_gemini_adaptive(
        self,
        prompt: str,
        *,
        post_id: str | None,
        operation: str,
        system_prompt: str | None,
        image_paths: list[Path] | None,
        expect_json: bool,
        temperature: float,
        estimated_tokens: int,
        expected_privacy_revision: int | None,
        expected_evidence_revision: int | None,
        job_lease: Any,
        similar_post_ids: Sequence[str],
        similar_post_dependencies: Sequence[dict[str, Any]],
        require_post_record: bool,
        preflight_check: Callable[[], None] | None,
    ) -> LLMResponse:
        max_attempts = max(1, int(self.settings.gemini_adaptive_max_model_attempts))
        attempted_models: list[str] = []
        exhausted_pools: set[str] = set()
        last_exc: Exception | None = None
        requires_vision = bool(image_paths)

        for attempt_idx in range(max_attempts):
            sel = self.model_selector.select_candidates(
                operation=operation,
                requires_vision=requires_vision,
                requires_json=expect_json,
                estimated_input_tokens=estimated_tokens,
                exclude_model_ids=attempted_models,
                exclude_pool_ids=sorted(exhausted_pools),
            )
            self.last_selection = sel.to_summary_dict()

            if sel.selected is None:
                if last_exc is not None:
                    raise last_exc
                err_cat = sel.error_category or "no_eligible_model"
                msg = f"No eligible Gemini model available for '{operation}' ({sel.summary_reason})."
                outcome = (
                    "deferred"
                    if err_cat in ("budget_exceeded", "daily_quota_exhausted", "quota_exhausted", "rate_limit")
                    else "unavailable"
                )
                self.db.record_provider_event(
                    post_id=post_id,
                    operation=operation,
                    provider="gemini",
                    model_id=self.settings.gemini_model,
                    outcome=outcome,
                    estimated_input_tokens=estimated_tokens,
                    error_category=err_cat,
                    retry_after_seconds=sel.earliest_retry_after,
                    sanitized_error=msg,
                )
                if err_cat == "budget_exceeded":
                    raise BudgetExceededError(msg, error_category="budget_exceeded")
                if err_cat in ("daily_quota_exhausted", "quota_exhausted", "rate_limit"):
                    raise RateLimitError(
                        msg,
                        retry_after=float(sel.earliest_retry_after or 60.0),
                        error_category=err_cat,
                        requires_manual_action=bool(sel.requires_manual_action),
                        quota_metric=sel.summary_reason,
                    )
                raise ProviderUnavailableError(
                    msg,
                    error_category=err_cat,
                    retry_after=sel.earliest_retry_after,
                    requires_manual_action=bool(sel.requires_manual_action),
                )

            entry = sel.selected.entry
            model_id = entry.model_id
            pool_id = entry.quota_pool_id

            try:
                res = self.quota_ledger.reserve_for_model(
                    model_id=model_id,
                    operation=operation,
                    requires_vision=requires_vision,
                    requires_json=expect_json,
                    estimated_input_tokens=estimated_tokens,
                    post_id=post_id,
                    job_lease=job_lease,
                    expected_privacy_revision=expected_privacy_revision,
                    expected_evidence_revision=expected_evidence_revision,
                    similar_post_ids=similar_post_ids,
                    similar_post_dependencies=similar_post_dependencies,
                    require_post_record=require_post_record,
                )
            except (
                PrivacyRevokedMidRunError,
                StaleEvidenceMidRunError,
                DependencyPrivacyRevokedError,
                StaleLeaseError,
                AnalysisDispatchBlockedError,
                BudgetExceededError,
            ):
                raise
            except QuotaRejectedError as qerr:
                last_exc = qerr
                if qerr.reason in ("cooldown_provider", "cooldown_project", "unknown_quota_limits") or qerr.requires_manual_action:
                    raise
                if qerr.reason == "cooldown_pool" or ("pool" in str(qerr).lower() and "limit reached" in str(qerr).lower()):
                    exhausted_pools.add(pool_id)
                    attempted_models.append(model_id)
                    continue
                if "project" in str(qerr).lower() and "limit reached" in str(qerr).lower():
                    raise
                attempted_models.append(model_id)
                continue

            dispatched_state = {"done": False}
            started = time.monotonic()

            def _final_dispatch_gate() -> None:
                nonlocal res, started
                if dispatched_state["done"]:
                    return
                if preflight_check is not None:
                    preflight_check()
                res = self.quota_ledger.mark_dispatched(res["reservation_id"])
                dispatched_state["done"] = True
                started = time.monotonic()

            # Phase A: Execution (local preparation runs BEFORE `_final_dispatch_gate` / HTTP send)
            try:
                gen_kwargs: dict[str, Any] = {
                    "system_prompt": system_prompt,
                    "image_paths": image_paths,
                    "expect_json": expect_json,
                    "temperature": temperature,
                }
                supports_preflight = False
                try:
                    sig = inspect.signature(self.gemini.generate)
                    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                    if "model_override" in sig.parameters or has_var_kw:
                        gen_kwargs["model_override"] = model_id
                    if "preflight_check" in sig.parameters or has_var_kw:
                        gen_kwargs["preflight_check"] = _final_dispatch_gate
                        supports_preflight = True
                except (TypeError, ValueError):
                    supports_preflight = False

                if not supports_preflight:
                    _final_dispatch_gate()

                resp = self.gemini.generate(prompt, **gen_kwargs)
            except (
                PrivacyRevokedMidRunError,
                StaleEvidenceMidRunError,
                DependencyPrivacyRevokedError,
                StaleLeaseError,
                AnalysisDispatchBlockedError,
                BudgetExceededError,
            ):
                if not dispatched_state["done"]:
                    self.quota_ledger.cancel_reservation(res["reservation_id"], reason="blocked_before_send")
                raise
            except QuotaRejectedError as qerr:
                if not dispatched_state["done"]:
                    self.quota_ledger.cancel_reservation(res["reservation_id"], reason=qerr.reason or "blocked_at_dispatch")
                last_exc = qerr
                if qerr.reason in ("cooldown_provider", "cooldown_project") or qerr.requires_manual_action:
                    raise
                if qerr.reason == "cooldown_pool":
                    exhausted_pools.add(pool_id)
                attempted_models.append(model_id)
                continue
            except Exception as exc:
                if not dispatched_state["done"]:
                    # Known-unsent failure (e.g., local file/image prep error): release reservation cleanly
                    # without recording a provider failure or consuming quota!
                    self.quota_ledger.cancel_reservation(res["reservation_id"], reason="unsent_prep_error")
                    raise
                elapsed_ms = int((time.monotonic() - started) * 1000)
                category, http_status, retry_after = classify_provider_exception(exc)
                pool_model_count = sum(
                    1
                    for cand in sel.all_candidates
                    if cand.entry.quota_pool_id == pool_id and cand.entry.enabled and cand.entry.verified
                )
                q_scope = self._classify_adaptive_quota_scope(
                    exc,
                    category,
                    pool_model_count=max(1, pool_model_count),
                )
                safe_err = self._safe_error(exc)
                self.quota_ledger.fail_reservation(
                    res["reservation_id"],
                    error_category=category,
                    http_status=http_status,
                    retry_after_seconds=retry_after,
                    error_message=safe_err,
                    duration_ms=elapsed_ms,
                    record_provider_event=True,
                    quota_scope=q_scope,
                    quota_metric=(
                        ",".join(getattr(exc, "quota_metrics", ()) or ())
                        or getattr(exc, "quota_metric", None)
                    ),
                    secrets_to_redact=[self.settings.gemini_api_key, self.settings.api_token],
                )
                last_exc = exc
                if q_scope == "model_isolated":
                    attempted_models.append(model_id)
                    continue
                if q_scope == "pool":
                    exhausted_pools.add(pool_id)
                    attempted_models.append(model_id)
                    # Only try another candidate if an independent pool exists; otherwise stop immediately
                    has_independent = any(
                        c.eligible
                        and c.entry.model_id not in attempted_models
                        and c.entry.quota_pool_id not in exhausted_pools
                        for c in sel.ranked_candidates
                    )
                    if has_independent:
                        continue
                raise

            # Phase B: Settlement (runs OUTSIDE execution try/except so post-response errors never call fail_reservation)
            elapsed_ms = int((time.monotonic() - started) * 1000)
            eff_in_tokens = resp.input_tokens if resp.input_tokens is not None else estimated_tokens
            eff_out_tokens = resp.output_tokens if resp.output_tokens is not None else estimate_input_tokens(resp.text)
            eff_total_tokens = (
                int(resp.tokens_used)
                if resp.tokens_used and int(resp.tokens_used) > 0
                else max(1, int(eff_in_tokens) + int(eff_out_tokens))
            )
            self.quota_ledger.settle_reservation(
                res["reservation_id"],
                actual_input_tokens=eff_in_tokens,
                actual_output_tokens=eff_out_tokens,
                actual_total_tokens=eff_total_tokens,
                duration_ms=elapsed_ms,
                record_usage_ledger=True,
                record_provider_event=True,
                usage_provenance=getattr(resp, "usage_provenance", None),
            )

            # Phase C: Post-response validation (actual usage stays settled once; typed exception propagates cleanly)
            if (
                post_id
                or similar_post_ids
                or similar_post_dependencies
                or job_lease is not None
                or expected_evidence_revision is not None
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
            return resp

        assert last_exc is not None
        raise last_exc

    def _ensure_cloud_budget(
        self,
        *,
        post_id: str | None,
        operation: str,
        estimated_tokens: int,
    ) -> None:
        try:
            ensure_llm_budget(self.db, self.settings, target_provider="gemini")
        except BudgetExceededError as exc:
            self.db.record_provider_event(
                post_id=post_id,
                operation=operation,
                provider="gemini",
                model_id=self.settings.gemini_model,
                outcome="deferred",
                estimated_input_tokens=estimated_tokens,
                error_category="budget_exceeded",
                retry_after_seconds=300.0,
                sanitized_error=self._safe_error(exc),
            )
            raise

    def generate(
        self,
        prompt: str,
        *,
        post_id: str | None = None,
        operation: str = "llm_call",
        system_prompt: str | None = None,
        image_paths: list[Path] | None = None,
        expect_json: bool = False,
        temperature: float = 0.2,
        expected_privacy_revision: int | None = None,
        expected_evidence_revision: int | None = None,
        job_lease: Any = None,
        similar_post_ids: Sequence[str] = (),
        similar_post_dependencies: Sequence[dict[str, Any]] = (),
        require_post_record: bool = False,
    ) -> LLMResponse:
        log = get_stage_logger("llm_router", post_id=post_id)
        mode = self.settings.llm_provider.lower().strip()
        estimated_tokens = estimate_input_tokens(prompt, system_prompt, image_paths)

        ensure_analysis_dispatch_allowed(
            self.db,
            self.settings,
            operation=operation,
            target_provider=mode if mode in ("gemini", "ollama", "mock") else None,
        )
        preflight = lambda: ensure_outbound_dispatch_authorized(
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
        preflight()

        if self.settings.local_only_mode and mode == "gemini":
            msg = "Cloud LLM provider 'gemini' is disabled when LOCAL_ONLY_MODE=true."
            self.db.record_provider_event(
                post_id=post_id,
                operation=operation,
                provider="gemini",
                model_id=self.settings.gemini_model,
                outcome="failed",
                estimated_input_tokens=estimated_tokens,
                error_category="local_only_blocked",
                sanitized_error=msg,
            )
            raise ProviderUnavailableError(msg, error_category="local_only_blocked")

        if mode == "mock":
            return self._call_and_record(
                self.mock,
                prompt,
                post_id=post_id,
                operation=operation,
                system_prompt=system_prompt,
                image_paths=image_paths,
                expect_json=expect_json,
                temperature=temperature,
                estimated_tokens=estimated_tokens,
                used_fallback=False,
                expected_privacy_revision=expected_privacy_revision,
                expected_evidence_revision=expected_evidence_revision,
                job_lease=job_lease,
                similar_post_ids=similar_post_ids,
                similar_post_dependencies=similar_post_dependencies,
                require_post_record=require_post_record,
                preflight_check=preflight,
            )

        if mode == "ollama":
            if self.settings.local_only_mode:
                validate_local_ollama_url(getattr(self.ollama, "base_url", self.settings.ollama_base_url))
            return self._call_and_record(
                self.ollama,
                prompt,
                post_id=post_id,
                operation=operation,
                system_prompt=system_prompt,
                image_paths=image_paths,
                expect_json=expect_json,
                temperature=temperature,
                estimated_tokens=estimated_tokens,
                used_fallback=False,
                expected_privacy_revision=expected_privacy_revision,
                expected_evidence_revision=expected_evidence_revision,
                job_lease=job_lease,
                similar_post_ids=similar_post_ids,
                similar_post_dependencies=similar_post_dependencies,
                require_post_record=require_post_record,
                preflight_check=preflight,
            )

        if mode == "gemini":
            if self.settings.gemini_adaptive_routing_enabled:
                return self._generate_gemini_adaptive(
                    prompt,
                    post_id=post_id,
                    operation=operation,
                    system_prompt=system_prompt,
                    image_paths=image_paths,
                    expect_json=expect_json,
                    temperature=temperature,
                    estimated_tokens=estimated_tokens,
                    expected_privacy_revision=expected_privacy_revision,
                    expected_evidence_revision=expected_evidence_revision,
                    job_lease=job_lease,
                    similar_post_ids=similar_post_ids,
                    similar_post_dependencies=similar_post_dependencies,
                    require_post_record=require_post_record,
                    preflight_check=preflight,
                )
            ensure_analysis_dispatch_allowed(
                self.db,
                self.settings,
                operation=operation,
                target_provider="gemini",
                target_model=self.settings.gemini_model,
            )
            self._ensure_cloud_budget(post_id=post_id, operation=operation, estimated_tokens=estimated_tokens)
            return self._call_and_record(
                self.gemini,
                prompt,
                post_id=post_id,
                operation=operation,
                system_prompt=system_prompt,
                image_paths=image_paths,
                expect_json=expect_json,
                temperature=temperature,
                estimated_tokens=estimated_tokens,
                used_fallback=False,
                expected_privacy_revision=expected_privacy_revision,
                expected_evidence_revision=expected_evidence_revision,
                job_lease=job_lease,
                similar_post_ids=similar_post_ids,
                similar_post_dependencies=similar_post_dependencies,
                require_post_record=require_post_record,
                preflight_check=preflight,
            )

        # auto mode: Gemini primary; Ollama fallback only when explicitly opted-in (OLLAMA_FALLBACK_ENABLED=true)
        primary_err: Exception | None = None
        fallback_used = False
        if self.settings.local_only_mode:
            if not self.settings.ollama_fallback_enabled:
                msg = "Cloud LLM provider 'gemini' is disabled when LOCAL_ONLY_MODE=true and Ollama fallback is disabled."
                self.db.record_provider_event(
                    post_id=post_id,
                    operation=operation,
                    provider="gemini",
                    model_id=self.settings.gemini_model,
                    outcome="failed",
                    estimated_input_tokens=estimated_tokens,
                    error_category="local_only_blocked",
                    sanitized_error=msg,
                )
                raise ProviderUnavailableError(msg, error_category="local_only_blocked")
            log.info("LOCAL_ONLY_MODE enabled; skipping cloud Gemini and using explicitly enabled Ollama")
        elif self.settings.gemini_api_key.strip():
            try:
                if self.settings.gemini_adaptive_routing_enabled:
                    return self._generate_gemini_adaptive(
                        prompt,
                        post_id=post_id,
                        operation=operation,
                        system_prompt=system_prompt,
                        image_paths=image_paths,
                        expect_json=expect_json,
                        temperature=temperature,
                        estimated_tokens=estimated_tokens,
                        expected_privacy_revision=expected_privacy_revision,
                        expected_evidence_revision=expected_evidence_revision,
                        job_lease=job_lease,
                        similar_post_ids=similar_post_ids,
                        similar_post_dependencies=similar_post_dependencies,
                        require_post_record=require_post_record,
                        preflight_check=preflight,
                    )
                ensure_analysis_dispatch_allowed(
                    self.db,
                    self.settings,
                    operation=operation,
                    target_provider="gemini",
                    target_model=self.settings.gemini_model,
                )
                self._ensure_cloud_budget(post_id=post_id, operation=operation, estimated_tokens=estimated_tokens)
                return self._call_and_record(
                    self.gemini,
                    prompt,
                    post_id=post_id,
                    operation=operation,
                    system_prompt=system_prompt,
                    image_paths=image_paths,
                    expect_json=expect_json,
                    temperature=temperature,
                    estimated_tokens=estimated_tokens,
                    used_fallback=False,
                    expected_privacy_revision=expected_privacy_revision,
                    expected_evidence_revision=expected_evidence_revision,
                    job_lease=job_lease,
                    similar_post_ids=similar_post_ids,
                    similar_post_dependencies=similar_post_dependencies,
                    require_post_record=require_post_record,
                    preflight_check=preflight,
                )
            except (
                PrivacyRevokedMidRunError,
                StaleEvidenceMidRunError,
                DependencyPrivacyRevokedError,
                StaleLeaseError,
            ):
                raise
            except AnalysisDispatchBlockedError as exc:
                if exc.state != "provider_suspended" or not self.settings.ollama_fallback_enabled:
                    raise
                primary_err = exc
                fallback_used = True
                log.warning("Gemini suspended; falling back to explicitly enabled Ollama")
            except (RateLimitError, ProviderUnavailableError) as exc:
                primary_err = exc
                if not self.settings.ollama_fallback_enabled:
                    log.warning(
                        "Gemini failed and Ollama fallback is disabled; deferring/failing cleanly",
                        extra={"error": self._safe_error(exc)},
                    )
                    raise
                fallback_used = True
                log.warning(
                    "Gemini failed, falling back to explicitly enabled Ollama",
                    extra={"error": self._safe_error(exc)},
                )
        else:
            if not self.settings.ollama_fallback_enabled:
                msg = "GEMINI_API_KEY is not configured and Ollama fallback is disabled."
                self.db.record_provider_event(
                    post_id=post_id,
                    operation=operation,
                    provider="gemini",
                    model_id=self.settings.gemini_model,
                    outcome="unavailable",
                    estimated_input_tokens=estimated_tokens,
                    error_category="unavailable",
                    sanitized_error=msg,
                )
                raise ProviderUnavailableError(msg, error_category="unavailable")
            log.info("No GEMINI_API_KEY configured; using explicitly enabled Ollama fallback")

        try:
            if self.settings.local_only_mode:
                validate_local_ollama_url(getattr(self.ollama, "base_url", self.settings.ollama_base_url))
            return self._call_and_record(
                self.ollama,
                prompt,
                post_id=post_id,
                operation=operation,
                system_prompt=system_prompt,
                image_paths=image_paths,
                expect_json=expect_json,
                temperature=temperature,
                estimated_tokens=estimated_tokens,
                used_fallback=fallback_used,
                expected_privacy_revision=expected_privacy_revision,
                expected_evidence_revision=expected_evidence_revision,
                job_lease=job_lease,
                similar_post_ids=similar_post_ids,
                similar_post_dependencies=similar_post_dependencies,
                require_post_record=require_post_record,
                preflight_check=preflight,
            )
        except ProviderUnavailableError as fallback_err:
            if isinstance(primary_err, RateLimitError):
                raise primary_err from fallback_err
            raise ProviderUnavailableError(
                f"Both primary and fallback failed. Primary={primary_err}; Fallback={fallback_err}"
            ) from fallback_err
