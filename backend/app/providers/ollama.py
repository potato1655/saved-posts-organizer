"""Local Ollama fallback provider (supports text and vision models)."""

from __future__ import annotations

import base64
import ipaddress
import socket
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit
import httpx

from app.providers.base import (
    LLMProvider,
    LLMResponse,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
    extract_json_from_text,
)

ALLOWED_LOCAL_OLLAMA_HOSTS = {"localhost", "localhost.localdomain", "127.0.0.1", "::1"}


def validate_local_ollama_url(
    base_url: str,
    *,
    resolve_dns: Callable[[str, int], list[str]] | None = None,
) -> str:
    """
    Validates that OLLAMA_BASE_URL points strictly to a loopback endpoint when LOCAL_ONLY_MODE=true.
    Rejects remote IPs, external hostnames, and non-HTTP(S) schemes.
    """
    raw = (base_url or "").strip().rstrip("/")
    if not raw:
        raise ProviderUnavailableError("OLLAMA_BASE_URL is empty while LOCAL_ONLY_MODE=true.")

    parts = urlsplit(raw)
    if parts.scheme.lower() not in ("http", "https"):
        raise ProviderUnavailableError(
            f"Unsupported OLLAMA_BASE_URL scheme '{parts.scheme}' in LOCAL_ONLY_MODE."
        )
    if parts.username or parts.password:
        raise ProviderUnavailableError("Credentials in OLLAMA_BASE_URL are not allowed.")

    hostname = (parts.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise ProviderUnavailableError("Missing hostname in OLLAMA_BASE_URL.")

    # IP literal check (allows 127.0.0.0/8 and ::1)
    try:
        ip_obj = ipaddress.ip_address(hostname.split("%", 1)[0])
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped:
            ip_obj = ip_obj.ipv4_mapped
        if not ip_obj.is_loopback:
            raise ProviderUnavailableError(
                f"Remote Ollama IP '{hostname}' is blocked when LOCAL_ONLY_MODE=true (loopback only)."
            )
        return raw
    except ValueError:
        pass

    if hostname not in ALLOWED_LOCAL_OLLAMA_HOSTS:
        raise ProviderUnavailableError(
            f"Remote Ollama hostname '{hostname}' is blocked when LOCAL_ONLY_MODE=true (loopback only)."
        )

    port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
    try:
        if resolve_dns is not None:
            ips = resolve_dns(hostname, port)
        else:
            infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
            ips = list({info[4][0] for info in infos if info and len(info) >= 5 and info[4]})
    except OSError as exc:
        raise ProviderUnavailableError(f"Failed resolving local Ollama host '{hostname}': {exc}") from exc

    if not ips:
        raise ProviderUnavailableError(f"Local Ollama host '{hostname}' resolved to no addresses.")

    for ip_str in ips:
        try:
            ip_obj = ipaddress.ip_address(ip_str.split("%", 1)[0])
            if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped:
                ip_obj = ip_obj.ipv4_mapped
            if not ip_obj.is_loopback:
                raise ProviderUnavailableError(
                    f"Ollama host '{hostname}' resolved to non-loopback IP '{ip_str}' in LOCAL_ONLY_MODE."
                )
        except ValueError as exc:
            raise ProviderUnavailableError(f"Invalid IP '{ip_str}' for Ollama host '{hostname}'.") from exc

    return raw


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        vision_model: str = "qwen2.5vl:7b",
        text_model: str = "qwen2.5:7b",
        timeout_seconds: float = 90.0,
        local_only_mode: bool = False,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.vision_model = vision_model
        self.text_model = text_model
        self.timeout_seconds = timeout_seconds
        self.local_only_mode = local_only_mode
        self._client = client

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        image_paths: list[Path] | None = None,
        expect_json: bool = False,
        temperature: float = 0.2,
        preflight_check: Callable[[], None] | None = None,
    ) -> LLMResponse:
        if self.local_only_mode:
            validate_local_ollama_url(self.base_url)

        if preflight_check is not None:
            preflight_check()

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
                with httpx.Client(timeout=self.timeout_seconds, trust_env=not self.local_only_mode) as client:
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
