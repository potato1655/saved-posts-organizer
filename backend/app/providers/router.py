"""Provider router: Gemini primary -> Ollama fallback, with 429/budget/telemetry awareness."""

from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Callable, Sequence

from app.budget import ensure_llm_budget
from app.config import Settings
from app.containment import AnalysisDispatchBlockedError, ensure_analysis_dispatch_allowed
from app.db import Database, StaleLeaseError
from app.logging_setup import get_stage_logger
from app.privacy import (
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
from app.providers.ollama import OllamaProvider, validate_local_ollama_url


class ProviderRouter:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        *,
        gemini: LLMProvider | None = None,
        ollama: LLMProvider | None = None,
        mock: LLMProvider | None = None,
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
            self.db.record_usage(resp.provider, resp.model, tokens_used=resp.tokens_used, post_id=post_id)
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
            except (PrivacyRevokedMidRunError, StaleEvidenceMidRunError, StaleLeaseError):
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
