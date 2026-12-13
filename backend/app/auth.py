"""Local API token generation and authentication dependency."""

from __future__ import annotations

import hmac
import os
import secrets
from pathlib import Path

from fastapi import HTTPException, Request, status

from app.config import Settings
from app.logging_setup import get_stage_logger


def resolve_or_create_api_token(settings: Settings) -> str:
    """
    Returns configured API_TOKEN, or generates and persists a random local token
    next to the SQLite DB so authentication is always enforced.
    Never logs the token value.
    """
    configured = (settings.api_token or "").strip()
    if configured:
        return configured

    token_file = settings.resolve_path(settings.db_path).parent / ".api_token"
    token_file.parent.mkdir(parents=True, exist_ok=True)
    if token_file.exists():
        existing = token_file.read_text(encoding="utf-8").strip()
        if existing:
            return existing

    token = secrets.token_urlsafe(32)
    token_file.write_text(token, encoding="utf-8")
    try:
        os.chmod(token_file, 0o600)
    except OSError:
        pass

    log = get_stage_logger("auth")
    log.info("Generated local API token file", extra={"token_file": str(token_file)})
    return token


def _extract_request_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return request.headers.get("X-API-Token", "").strip()


def require_api_token(request: Request) -> None:
    """FastAPI dependency enforcing local API token auth on sensitive endpoints."""
    expected = getattr(request.app.state, "api_token", "")
    provided = _extract_request_token(request)
    if not expected or not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid local API token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
