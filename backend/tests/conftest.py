"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=str(tmp_path / "test.db"),
        media_cache_dir=str(tmp_path / "media_cache"),
        debug_output_dir=str(tmp_path / "debug_output"),
        llm_provider="mock",
        enable_background_worker=False,
        debug_mode=True,
        api_token="test-local-token",
    )


@pytest.fixture()
def app(test_settings: Settings):
    return create_app(test_settings)


@pytest.fixture()
def client(app):
    with TestClient(app, headers={"Authorization": "Bearer test-local-token"}) as c:
        yield c
