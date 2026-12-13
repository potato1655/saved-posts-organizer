"""Local Ollama fallback provider (supports text and vision models)."""

from __future__ import annotations

import base64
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
)


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        vision_model: str = "qwen2.5vl:7b",
        text_model: str = "qwen2.5:7b",
        timeout_seconds: float = 90.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.vision_model = vision_model
        self.text_model = text_model
        self.timeout_seconds = timeout_seconds
        self._client = client

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        image_paths: list[Path] | None = None,
        expect_json: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        valid_images = [p for p in (image_paths or []) if p.exists()]
        model = self.vision_model if valid_images else self.text_model

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if valid_images:
            user_msg["images"] = [base64.b64encode(p.read_bytes()).decode("ascii") for p in valid_images]
        messages.append(user_msg)

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if expect_json:
            body["format"] = "json"

        endpoint = f"{self.base_url}/api/chat"
        try:
            if self._client is not None:
                resp = self._client.post(endpoint, json=body, timeout=self.timeout_seconds)
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(endpoint, json=body)
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"Ollama unreachable at {self.base_url}: {exc}") from exc

        if resp.status_code == 429:
            raise RateLimitError("Ollama returned 429", retry_after=15.0)
        if resp.status_code >= 400:
            raise ProviderError(f"Ollama error ({resp.status_code}): {resp.text[:300]}")

        data = resp.json()
        text = data.get("message", {}).get("content", "")
        tokens = int(data.get("prompt_eval_count") or 0) + int(data.get("eval_count") or 0)
        parsed = extract_json_from_text(text) if expect_json else None

        return LLMResponse(
            text=text,
            provider=self.name,
            model=model,
            tokens_used=tokens,
            parsed_json=parsed,
            raw=data,
        )
