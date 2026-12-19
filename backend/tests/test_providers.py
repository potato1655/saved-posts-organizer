"""Milestone 3 tests: Gemini provider, Ollama fallback, 429 handling, and monthly budget caps."""

from __future__ import annotations

import json
from pathlib import Path
import httpx
from PIL import Image
import pytest

from app.config import Settings
from app.db import Database
from app.providers.base import BudgetExceededError, ProviderUnavailableError, RateLimitError
from app.providers.gemini import GeminiProvider
from app.providers.ollama import OllamaProvider
from app.providers.router import ProviderRouter


def _make_sample_image(path: Path) -> Path:
    img = Image.new("RGB", (64, 64), color=(120, 180, 220))
    img.save(path, format="JPEG")
    return path


def test_gemini_provider_text_and_vision(tmp_path: Path):
    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": json.dumps({"summary": "A blue sky test image", "confidence": 0.9})}
                            ]
                        }
                    }
                ],
                "usageMetadata": {"totalTokenCount": 142},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GeminiProvider(api_key="test-key", model="gemini-3.8-flash", client=client)

    img_path = _make_sample_image(tmp_path / "sample.jpg")
    resp = provider.generate("Describe this image", image_paths=[img_path], expect_json=True)
    assert resp.provider == "gemini"
    assert resp.tokens_used == 142
    assert resp.parsed_json == {"summary": "A blue sky test image", "confidence": 0.9}
    parts = captured_requests[0]["contents"][0]["parts"]
    assert parts[0]["inlineData"]["mimeType"] == "image/jpeg"
    assert parts[1]["text"] == "Describe this image"


def test_gemini_429_triggers_ollama_fallback(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "test.db"),
        gemini_api_key="test-key",
        llm_provider="auto",
        ollama_fallback_enabled=True,
    )

    def gemini_429(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "12"}, text="Quota exceeded")

    def ollama_ok(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == settings.ollama_text_model
        return httpx.Response(
            200,
            json={
                "message": {"content": '{"summary": "Ollama fallback worked"}'},
                "prompt_eval_count": 20,
                "eval_count": 15,
            },
        )

    gemini = GeminiProvider(api_key="test-key", client=httpx.Client(transport=httpx.MockTransport(gemini_429)))
    ollama = OllamaProvider(
        text_model=settings.ollama_text_model,
        vision_model=settings.ollama_model,
        client=httpx.Client(transport=httpx.MockTransport(ollama_ok)),
    )
    router = ProviderRouter(settings=settings, db=db, gemini=gemini, ollama=ollama)

    resp = router.generate("Analyze caption", expect_json=True)
    assert resp.provider == "ollama"
    assert resp.parsed_json == {"summary": "Ollama fallback worked"}
    usage = db.get_monthly_usage()
    assert usage["requests"] == 1
    assert usage["tokens"] == 35


def test_router_raises_rate_limit_when_both_fail(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "test.db"),
        gemini_api_key="test-key",
        llm_provider="auto",
        ollama_fallback_enabled=True,
    )

    def gemini_429(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Rate limited")

    def ollama_down(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    gemini = GeminiProvider(api_key="test-key", client=httpx.Client(transport=httpx.MockTransport(gemini_429)))
    ollama = OllamaProvider(client=httpx.Client(transport=httpx.MockTransport(ollama_down)))
    router = ProviderRouter(settings=settings, db=db, gemini=gemini, ollama=ollama)

    with pytest.raises(RateLimitError):
        router.generate("Hello")


def test_default_provider_is_gemini_and_never_calls_ollama(tmp_path: Path):
    fresh = Settings(_env_file=None, db_path=str(tmp_path / "default.db"))
    assert fresh.llm_provider == "gemini"
    assert fresh.ollama_fallback_enabled is False
    assert fresh.ollama_enabled is False

    db = Database(tmp_path / "default.db")
    db.init_schema()

    def forbid_ollama(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Ollama must never be probed or called unless explicitly enabled")

    forbidden_ollama = OllamaProvider(
        client=httpx.Client(transport=httpx.MockTransport(forbid_ollama))
    )

    def gemini_429(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Rate limited")

    gemini = GeminiProvider(api_key="test-key", client=httpx.Client(transport=httpx.MockTransport(gemini_429)))

    # 1. Default gemini mode raises RateLimitError without touching Ollama
    router_default = ProviderRouter(
        settings=fresh.model_copy(update={"gemini_api_key": "test-key"}),
        db=db,
        gemini=gemini,
        ollama=forbidden_ollama,
    )
    with pytest.raises(RateLimitError):
        router_default.generate("Analyze caption")

    # 2. Legacy auto mode with default ollama_fallback_enabled=False also never touches Ollama
    db2 = Database(tmp_path / "default_auto.db")
    db2.init_schema()
    router_auto_disabled = ProviderRouter(
        settings=fresh.model_copy(update={"gemini_api_key": "test-key", "llm_provider": "auto"}),
        db=db2,
        gemini=gemini,
        ollama=forbidden_ollama,
    )
    with pytest.raises(RateLimitError):
        router_auto_disabled.generate("Analyze caption")


def test_monthly_budget_enforcement(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    def gemini_ok(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"totalTokenCount": 50},
            },
        )

    gemini_client = httpx.Client(transport=httpx.MockTransport(gemini_ok))
    gemini = GeminiProvider(api_key="test-key", model="gemini-3.8-flash", client=gemini_client)
    settings = Settings(
        db_path=str(tmp_path / "test.db"),
        llm_provider="gemini",
        gemini_api_key="test-key",
        monthly_request_budget=2,
        monthly_token_budget=1000,
    )
    router = ProviderRouter(settings=settings, db=db, gemini=gemini)

    router.generate("First")
    router.generate("Second")
    with pytest.raises(BudgetExceededError):
        router.generate("Third should exceed cloud request cap")

    # Mock and local Ollama remain unblocked by cloud budget exhaustion
    mock_router = ProviderRouter(
        settings=settings.model_copy(update={"llm_provider": "mock"}),
        db=db,
    )
    assert mock_router.generate("Fourth offline mock").provider == "mock"
