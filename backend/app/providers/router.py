"""Provider router: Gemini primary -> Ollama fallback, with 429/budget awareness."""

from __future__ import annotations

from pathlib import Path

from app.budget import ensure_llm_budget
from app.config import Settings
from app.db import Database
from app.logging_setup import get_stage_logger
from app.providers.base import (
    LLMProvider,
    LLMResponse,
    ProviderUnavailableError,
    RateLimitError,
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

    def generate(
        self,
        prompt: str,
        *,
        post_id: str | None = None,
        system_prompt: str | None = None,
        image_paths: list[Path] | None = None,
        expect_json: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        log = get_stage_logger("llm_router", post_id=post_id)
        mode = self.settings.llm_provider.lower().strip()

        ensure_llm_budget(self.db, self.settings)

        if self.settings.local_only_mode and mode == "gemini":
            raise ProviderUnavailableError("Cloud LLM provider 'gemini' is disabled when LOCAL_ONLY_MODE=true.")

        if mode == "mock":
            resp = self.mock.generate(
                prompt,
                system_prompt=system_prompt,
                image_paths=image_paths,
                expect_json=expect_json,
                temperature=temperature,
            )
            self.db.record_usage(resp.provider, resp.model, tokens_used=resp.tokens_used, post_id=post_id)
            return resp

        if mode == "ollama":
            if self.settings.local_only_mode:
                validate_local_ollama_url(getattr(self.ollama, "base_url", self.settings.ollama_base_url))
            resp = self.ollama.generate(
                prompt,
                system_prompt=system_prompt,
                image_paths=image_paths,
                expect_json=expect_json,
                temperature=temperature,
            )
            self.db.record_usage(resp.provider, resp.model, tokens_used=resp.tokens_used, post_id=post_id)
            return resp

        if mode == "gemini":
            resp = self.gemini.generate(
                prompt,
                system_prompt=system_prompt,
                image_paths=image_paths,
                expect_json=expect_json,
                temperature=temperature,
            )
            self.db.record_usage(resp.provider, resp.model, tokens_used=resp.tokens_used, post_id=post_id)
            return resp

        # auto mode: Gemini primary -> Ollama fallback (unless LOCAL_ONLY_MODE skips cloud LLMs)
        primary_err: Exception | None = None
        if self.settings.local_only_mode:
            log.info("LOCAL_ONLY_MODE enabled; skipping cloud Gemini and using local Ollama only")
        elif self.settings.gemini_api_key.strip():
            try:
                resp = self.gemini.generate(
                    prompt,
                    system_prompt=system_prompt,
                    image_paths=image_paths,
                    expect_json=expect_json,
                    temperature=temperature,
                )
                self.db.record_usage(resp.provider, resp.model, tokens_used=resp.tokens_used, post_id=post_id)
                return resp
            except (RateLimitError, ProviderUnavailableError) as exc:
                primary_err = exc
                log.warning(
                    "Gemini failed, falling back to Ollama",
                    extra={"error": str(exc)},
                )
        else:
            log.info("No GEMINI_API_KEY configured; using Ollama fallback")

        try:
            if self.settings.local_only_mode:
                validate_local_ollama_url(getattr(self.ollama, "base_url", self.settings.ollama_base_url))
            resp = self.ollama.generate(
                prompt,
                system_prompt=system_prompt,
                image_paths=image_paths,
                expect_json=expect_json,
                temperature=temperature,
            )
            self.db.record_usage(resp.provider, resp.model, tokens_used=resp.tokens_used, post_id=post_id)
            return resp
        except ProviderUnavailableError as fallback_err:
            if isinstance(primary_err, RateLimitError):
                raise primary_err from fallback_err
            raise ProviderUnavailableError(
                f"Both primary and fallback failed. Primary={primary_err}; Fallback={fallback_err}"
            ) from fallback_err
