"""Gemini API free-tier provider via REST (supports text and multimodal vision)."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any
import httpx

from app.providers.base import (
    LLMProvider,
    LLMResponse,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
    extract_json_from_text,
    sanitize_error_message,
)


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.8-flash",
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._client = client

    def _build_parts(self, prompt: str, image_paths: list[Path] | None) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        if image_paths:
            for img_path in image_paths:
                if not img_path.exists():
                    continue
                mime, _ = mimetypes.guess_type(str(img_path))
                mime = mime or "image/jpeg"
                b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        parts.append({"text": prompt})
        return parts

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        image_paths: list[Path] | None = None,
        expect_json: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        if not self.api_key:
            raise ProviderUnavailableError("GEMINI_API_KEY is not configured")

        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {"x-goog-api-key": self.api_key}
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": self._build_parts(prompt, image_paths)}],
            "generationConfig": {"temperature": temperature},
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if expect_json:
            body["generationConfig"]["responseMimeType"] = "application/json"

        try:
            if self._client is not None:
                resp = self._client.post(endpoint, headers=headers, json=body, timeout=self.timeout_seconds)
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(endpoint, headers=headers, json=body)
        except httpx.HTTPError as exc:
            safe_msg = sanitize_error_message(f"Gemini HTTP connection error: {exc}", [self.api_key])
            raise ProviderUnavailableError(
                safe_msg, error_category="timeout_or_network"
            ) from exc

        if resp.status_code == 429:
            retry_after = float(resp.headers.get("Retry-After", "30") or 30)
            safe_body = sanitize_error_message(resp.text[:300], [self.api_key])
            lower = safe_body.lower()
            category = "quota_exhausted" if "quota" in lower else "rate_limit"
            raise RateLimitError(
                f"Gemini rate limited (429): {safe_body}",
                retry_after=retry_after,
                status_code=429,
                error_category=category,
            )

        if resp.status_code in (403, 503):
            safe_body = sanitize_error_message(resp.text[:300], [self.api_key])
            lower = safe_body.lower()
            if "quota" in lower or "rate" in lower or "resource_exhausted" in lower:
                raise RateLimitError(
                    f"Gemini quota/capacity error ({resp.status_code}): {safe_body}",
                    status_code=resp.status_code,
                    error_category="quota_exhausted" if resp.status_code == 403 else "service_overload",
                )
            cat = "billing_or_permission" if resp.status_code == 403 else "service_overload"
            raise ProviderUnavailableError(
                f"Gemini unavailable ({resp.status_code}): {safe_body}",
                status_code=resp.status_code,
                error_category=cat,
            )

        if resp.status_code >= 400:
            safe_body = sanitize_error_message(resp.text[:300], [self.api_key])
            if resp.status_code == 401:
                cat = "auth_error"
            elif resp.status_code == 404:
                cat = "model_invalid"
            elif resp.status_code == 400:
                cat = "bad_request"
            else:
                cat = "provider_error"
            raise ProviderError(
                f"Gemini error ({resp.status_code}): {safe_body}",
                status_code=resp.status_code,
                error_category=cat,
            )

        data = resp.json()
        candidates = data.get("candidates") or []
        text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts)

        usage = data.get("usageMetadata") or {}
        tokens = int(usage.get("totalTokenCount") or 0)
        parsed = extract_json_from_text(text) if expect_json else None

        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            tokens_used=tokens,
            parsed_json=parsed,
            raw=data,
        )
