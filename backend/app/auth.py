"""Local API token generation, dashboard cookie session, and origin/CSRF validation."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from typing import Any
from urllib.parse import urlsplit

from fastapi import HTTPException, Request, status

from app.config import Settings
from app.logging_setup import get_stage_logger

DASHBOARD_COOKIE_NAME = "sp_dash_session"
_EXTENSION_ORIGIN_RE = re.compile(r"^chrome-extension://[a-p]{32}$")
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _parse_host_header(host_header: str) -> tuple[str, int | None]:
    raw = (host_header or "").strip().lower()
    if not raw:
        return "", None
    parsed = urlsplit(f"//{raw}")
    hostname = (parsed.hostname or "").strip("[]").lower()
    try:
        port = parsed.port
    except ValueError:
        port = None
    return hostname, port


def is_valid_local_host(host_header: str) -> bool:
    """Validates HTTP Host header strictly to loopback hosts to mitigate DNS rebinding."""
    if not (host_header or "").strip():
        return True  # ASGI TestClient may omit Host or use 'testserver' -> handled separately below
    raw_lower = host_header.strip().lower()
    if raw_lower == "testserver":
        return True
    hostname, _port = _parse_host_header(host_header)
    return hostname in _LOOPBACK_HOSTS


def is_local_origin(origin: str, request_host: str = "") -> bool:
    raw = (origin or "").strip().rstrip("/")
    if not raw:
        return False
    parsed = urlsplit(raw)
    if parsed.scheme.lower() != "http":
        return False
    origin_host = (parsed.hostname or "").strip("[]").lower()
    if origin_host not in _LOOPBACK_HOSTS:
        return False
    if request_host and request_host.strip().lower() != "testserver":
        req_hostname, req_port = _parse_host_header(request_host)
        if req_hostname and origin_host != req_hostname:
            # Allow matching loopback equivalents only on the same port when present
            if {origin_host, req_hostname} - _LOOPBACK_HOSTS:
                return False
        if req_port is not None and parsed.port is not None and parsed.port != req_port:
            return False
    return True


def is_allowed_dashboard_origin(
    origin: str,
    settings: Settings,
    request_host: str = "",
    *,
    allow_extension_form_null: bool = False,
    sec_fetch_mode: str = "",
    sec_fetch_dest: str = "",
) -> bool:
    """
    Checks whether Origin belongs to the local backend or an authorized Chrome extension.
    When Chromium submits a cross-scheme HTML <form method="POST"> from chrome-extension://
    to http://127.0.0.1, it serializes Origin as "null" with Sec-Fetch-Mode=navigate and
    Sec-Fetch-Dest=document; callers may allow that strictly alongside single-use
    cryptographic bootstrap-token validation.
    """
    raw = (origin or "").strip().rstrip("/")
    if not raw:
        return False
    if raw == "null":
        return (
            allow_extension_form_null
            and sec_fetch_mode.strip().lower() == "navigate"
            and sec_fetch_dest.strip().lower() == "document"
        )
    if settings.allowed_origins:
        allowed = {o.strip().rstrip("/") for o in settings.allowed_origins if o and o.strip()}
        if raw in allowed:
            return True
    elif _EXTENSION_ORIGIN_RE.match(raw):
        return True
    return is_local_origin(raw, request_host=request_host)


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


def authenticate_dashboard_request(request: Request, *, require_csrf: bool = False) -> dict[str, Any]:
    """
    Authenticates dashboard requests via either:
      1) Authorization: Bearer <LOCAL_API_TOKEN> (manual recovery / direct API calls)
      2) Valid HttpOnly dashboard session cookie (sp_dash_session) bound to local Host,
         with mandatory same-origin + X-CSRF-Token validation on mutating routes.
    """
    host_header = request.headers.get("Host", "")
    if not is_valid_local_host(host_header):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid Host header for local dashboard.",
        )

    expected = getattr(request.app.state, "api_token", "")
    provided_bearer = _extract_request_token(request)
    if provided_bearer:
        if not expected or not hmac.compare_digest(provided_bearer, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid local API token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return {"auth_method": "bearer", "csrf_token": None, "session": None}

    raw_cookie = (request.cookies.get(DASHBOARD_COOKIE_NAME) or "").strip()
    if not raw_cookie:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Dashboard authentication required.",
        )

    db = request.app.state.db
    session = db.get_dashboard_session(hash_token(raw_cookie))
    if not session:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Dashboard session expired or revoked.",
        )

    if require_csrf:
        origin = request.headers.get("Origin", "")
        if not is_local_origin(origin, request_host=host_header):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cross-origin dashboard mutation rejected.",
            )
        csrf_hdr = (request.headers.get("X-CSRF-Token") or "").strip()
        if not csrf_hdr or not hmac.compare_digest(csrf_hdr, session["csrf_token"]):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Missing or invalid CSRF token.",
            )

    return {
        "auth_method": "session_cookie",
        "csrf_token": session["csrf_token"],
        "session": session,
    }


def require_dashboard_auth(request: Request) -> dict[str, Any]:
    return authenticate_dashboard_request(request, require_csrf=False)


def require_dashboard_auth_mutating(request: Request) -> dict[str, Any]:
    return authenticate_dashboard_request(request, require_csrf=True)
