"""
Phase 2B.2.3 — Isolated one-shot Gemini live verification harness (OFFLINE BY DEFAULT).

Design guarantees:
- Defaults to `--mode offline` using httpx.MockTransport; zero outbound network calls.
- Live mode requires BOTH `--mode live` and `--confirm-single-live-request`.
- Uses a brand-new temporary SQLite database; never accesses production DB or .env.
- Constructs Settings with `_env_file=None` and explicit isolation overrides so
  inherited production environment variables cannot silently alter behavior.
- Uses the real ProviderRouter + TransactionalQuotaLedger with
  `enable_background_worker=True` in memory ONLY; never constructs QueueWorker,
  never starts FastAPI/uvicorn, and never weakens containment.py.
- Wraps httpx transport in SingleRequestTransportGate enforcing <= 1 HTTP request
  at the transport boundary independently of router settings.
- Disables redirects (`follow_redirects=False`), retries, fallback, and external search.
- Explicitly validates usable non-empty output, provider-returned `modelVersion` vs
  requested model, usageMetadata validity, token provenance, and ledger transitions.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.models import PostCaptureRequest  # noqa: E402
from app.providers.base import sanitize_error_message  # noqa: E402
from app.providers.model_catalog import ModelCatalogEntry  # noqa: E402
from app.providers.gemini import GeminiProvider  # noqa: E402
from app.providers.quota_ledger import TransactionalQuotaLedger  # noqa: E402
from app.providers.router import ProviderRouter  # noqa: E402

DEFAULT_TARGET_MODEL = "gemini-3.5-flash-lite"
SYNTHETIC_POST_ID = "ig_probe_synthetic_001"
SYNTHETIC_PROMPT = (
    "Return a single JSON object with keys 'summary' and 'topic' describing this "
    "synthetic text: 'Public library extends Saturday reading hours until 5 PM.'"
)


class SingleRequestLimitExceeded(RuntimeError):
    """Raised at the transport boundary if code attempts more than one HTTP request."""


class SingleRequestTransportGate(httpx.BaseTransport):
    """Hard transport-level gate permitting at most `max_requests` outbound HTTP calls."""

    def __init__(self, inner: httpx.BaseTransport, *, max_requests: int = 1) -> None:
        self._inner = inner
        self._max_requests = max(1, int(max_requests))
        self._lock = threading.Lock()
        self.request_count = 0
        self.blocked_count = 0
        self.last_status_code: int | None = None
        self.recorded_requests: list[dict[str, str]] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            if self.request_count >= self._max_requests:
                self.blocked_count += 1
                raise SingleRequestLimitExceeded(
                    f"Transport gate blocked request #{self.request_count + 1} "
                    f"(hard limit={self._max_requests})."
                )
            self.request_count += 1
            self.recorded_requests.append(
                {
                    "method": request.method,
                    "scheme": request.url.scheme,
                    "host": request.url.host,
                    "path": request.url.path,
                }
            )
        response = self._inner.handle_request(request)
        with self._lock:
            self.last_status_code = int(response.status_code)
        return response

    def close(self) -> None:
        self._inner.close()


def _is_model_version_match(requested_model: str, returned_model: str | None) -> bool:
    req = (requested_model or "").strip().lower()
    ret = (returned_model or "").strip().lower()
    if not req or not ret:
        return False
    # Exact alias match OR explicitly supported numeric/date version suffix only
    # (e.g. -001 or -2026-12-01). Rejects unexpected preview/exp/other variants.
    if ret == req:
        return True
    return re.fullmatch(rf"{re.escape(req)}-(?:\d{{3}}|\d{{4}}-\d{{2}}-\d{{2}})", ret) is not None


def _parse_strict_nonneg_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    return None


def _parse_strict_structured_output(raw_text: Any) -> bool:
    if not isinstance(raw_text, str):
        return False
    cleaned = raw_text.strip()
    if not cleaned:
        return False
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        return False
    if not isinstance(parsed, dict):
        return False
    summary = parsed.get("summary")
    topic = parsed.get("topic")
    return (
        isinstance(summary, str)
        and bool(summary.strip())
        and isinstance(topic, str)
        and bool(topic.strip())
    )


def _extract_finish_reason(raw: Any) -> str | None:
    if not isinstance(raw, dict):
        return None
    candidates = raw.get("candidates")
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        return None
    fr = candidates[0].get("finishReason")
    return fr.strip() if isinstance(fr, str) and fr.strip() else None


def _evaluate_ledger_reconciliation(
    ledger_snapshot: dict[str, Any],
    *,
    target_model: str,
    tokens_used: int,
    input_tokens: int | None,
    output_tokens: int | None,
) -> tuple[bool, bool, bool]:
    reservations = ledger_snapshot.get("reservations", [])
    usage_rows = ledger_snapshot.get("usage_ledger", [])
    events = ledger_snapshot.get("provider_call_events", [])

    res_settled = False
    if len(reservations) == 1:
        res0 = reservations[0]
        input_matches = input_tokens is None or res0.get("actual_input_tokens") == input_tokens
        output_matches = output_tokens is None or res0.get("actual_output_tokens") == output_tokens
        res_settled = (
            res0.get("state") == "settled"
            and res0.get("model_id") == target_model
            and res0.get("usage_provenance") == "provider_reported"
            and res0.get("actual_total_tokens") == tokens_used
            and input_matches
            and output_matches
        )

    usage_ok = (
        len(usage_rows) == 1
        and usage_rows[0].get("provider") == "gemini"
        and usage_rows[0].get("model") == target_model
        and usage_rows[0].get("tokens_used") == tokens_used
        and usage_rows[0].get("usage_provenance") == "provider_reported"
    )

    event_ok = (
        len(events) == 1
        and events[0].get("provider") == "gemini"
        and events[0].get("model_id") == target_model
        and events[0].get("outcome") == "success"
        and events[0].get("http_status") == 200
        and events[0].get("actual_tokens") == tokens_used
        and events[0].get("usage_provenance") == "provider_reported"
    )
    return res_settled, usage_ok, event_ok


def _validate_usage_metadata_consistency(raw: Any) -> bool:
    if not isinstance(raw, dict):
        return False
    usage = raw.get("usageMetadata")
    if not isinstance(usage, dict):
        return False
    prompt = _parse_strict_nonneg_int(usage.get("promptTokenCount"))
    cand = _parse_strict_nonneg_int(usage.get("candidatesTokenCount"))
    total = _parse_strict_nonneg_int(usage.get("totalTokenCount"))
    if prompt is None or cand is None or total is None:
        return False
    thoughts_raw = usage.get("thoughtsTokenCount")
    tool_raw = usage.get("toolUsePromptTokenCount")
    thoughts = 0
    tool_use = 0
    if thoughts_raw is not None:
        parsed_thoughts = _parse_strict_nonneg_int(thoughts_raw)
        if parsed_thoughts is None:
            return False
        thoughts = parsed_thoughts
    if tool_raw is not None:
        parsed_tool = _parse_strict_nonneg_int(tool_raw)
        if parsed_tool is None:
            return False
        tool_use = parsed_tool
    min_expected_total = prompt + cand + thoughts + tool_use
    return total > 0 and total >= min_expected_total


def build_isolated_settings(
    tmp_dir: Path,
    *,
    api_key: str,
    target_model: str = DEFAULT_TARGET_MODEL,
) -> Settings:
    """
    Constructs isolated Settings without loading .env or honoring inherited
    production DB/budget/routing/worker environment variables.
    """
    db_file = tmp_dir / "probe_isolated.db"
    media_dir = tmp_dir / "media_cache"
    debug_dir = tmp_dir / "debug_output"
    media_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        _env_file=None,
        debug_mode=False,
        local_only_mode=False,
        api_token="probe-isolated-no-http-server",
        allowed_origins=[],
        db_path=str(db_file),
        media_cache_dir=str(media_dir),
        debug_output_dir=str(debug_dir),
        llm_provider="gemini",
        gemini_api_key=api_key,
        gemini_model=target_model,
        gemini_adaptive_routing_enabled=True,
        gemini_adaptive_max_model_attempts=1,
        gemini_allow_paid_models=False,
        gemini_allow_unknown_quota_dispatch=False,
        gemini_default_output_token_allowance=256,
        gemini_rpm_limit=1,
        gemini_tpm_limit=4096,
        gemini_rpd_limit=1,
        gemini_project_scope="phase2b2_3_probe",
        gemini_project_rpm_limit=1,
        gemini_project_tpm_limit=4096,
        gemini_project_rpd_limit=1,
        ollama_enabled=False,
        ollama_fallback_enabled=False,
        enable_background_worker=True,  # In-memory ONLY; QueueWorker is never constructed or started.
        monthly_request_budget=10,
        monthly_token_budget=20_000,
    )


def _seed_isolated_db(db: Database, *, target_model: str, project_scope: str) -> None:
    db.init_schema()
    db.upsert_quota_pool(
        "gemini:probe_isolated_pool",
        rpm_limit=1,
        tpm_limit=4096,
        rpd_limit=1,
        notes="Temporary isolated probe ceiling (not production quota).",
    )
    db.upsert_model_catalog_entry(
        ModelCatalogEntry(
            model_id=target_model,
            display_name=target_model,
            provider="gemini",
            supports_text=True,
            supports_vision=False,
            supports_structured_json=True,
            context_token_limit=32768,
            output_token_limit=2048,
            free_tier_eligible=True,
            enabled=True,
            verified=True,
            quota_pool_id="gemini:probe_isolated_pool",
            rpm_limit=1,
            tpm_limit=4096,
            rpd_limit=1,
            priority_tier=10,
            config_source="probe_isolated_fixture",
            verified_at="2026-12-25T00:00:00+00:00",
        ).to_db_dict()
    )
    # Seed one synthetic, non-private text-only post.
    post_payload = PostCaptureRequest(
        post_id=SYNTHETIC_POST_ID,
        url="https://www.instagram.com/p/SYNTHETIC_PROBE/",
        author="synthetic_probe_account",
        caption="Public library extends Saturday reading hours until 5 PM.",
        hashtags=[],
        comments=[],
        media_urls=[],
        media_type="text",
        raw_captured={"synthetic": True, "is_private": False},
    )
    post_row, _ = db.upsert_captured_post(post_payload)
    return str(post_row["id"]) if isinstance(post_row, dict) else str(post_row)


def _default_offline_mock_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "modelVersion": DEFAULT_TARGET_MODEL,
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "text": '{"summary":"Library extends Saturday hours.","topic":"community"}'
                            }
                        ],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 42,
                "candidatesTokenCount": 14,
                "totalTokenCount": 56,
            },
        },
    )


def _read_ledger_snapshot(db: Database) -> dict[str, Any]:
    with db.connect() as conn:
        reservations = [
            dict(r)
            for r in conn.execute(
                "SELECT reservation_id, model_id, quota_pool_id, state, "
                "actual_input_tokens, actual_output_tokens, actual_total_tokens, "
                "usage_provenance, error_category, http_status "
                "FROM quota_reservations ORDER BY reservation_id"
            ).fetchall()
        ]
        usage_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT provider, model, tokens_used, usage_provenance "
                "FROM usage_ledger ORDER BY id"
            ).fetchall()
        ]
        events = [
            dict(r)
            for r in conn.execute(
                "SELECT provider, model_id, outcome, actual_tokens, estimated_input_tokens, "
                "usage_provenance, error_category, http_status "
                "FROM provider_call_events ORDER BY id"
            ).fetchall()
        ]
    return {
        "reservations": reservations,
        "usage_ledger": usage_rows,
        "provider_call_events": events,
    }


def run_probe(
    *,
    mode: str = "offline",
    target_model: str = DEFAULT_TARGET_MODEL,
    api_key: str = "SYNTHETIC_OFFLINE_KEY",
    transport: httpx.BaseTransport | None = None,
    timeout_seconds: float = 30.0,
    confirm_single_live_request: bool = False,
) -> dict[str, Any]:
    if mode not in ("offline", "live"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if mode == "live" and not confirm_single_live_request:
        raise RuntimeError(
            "Live mode refused: explicit --confirm-single-live-request flag is required."
        )
    if mode == "live" and not (api_key or "").strip():
        raise RuntimeError("Live mode refused: GEMINI_API_KEY must be provided via environment.")

    with tempfile.TemporaryDirectory(prefix="saved_posts_probe_") as tmp_str:
        tmp_dir = Path(tmp_str)
        settings = build_isolated_settings(tmp_dir, api_key=api_key, target_model=target_model)
        db = Database(settings.db_path)
        seeded_post_id = _seed_isolated_db(db, target_model=target_model, project_scope=settings.gemini_project_scope)

        inner_transport: httpx.BaseTransport
        if mode == "offline":
            inner_transport = transport or httpx.MockTransport(_default_offline_mock_handler)
        else:
            inner_transport = transport or httpx.HTTPTransport(retries=0)

        gate = SingleRequestTransportGate(inner_transport, max_requests=1)

        with httpx.Client(
            transport=gate,
            follow_redirects=False,
            timeout=timeout_seconds,
        ) as http_client:
            gemini = GeminiProvider(
                api_key=api_key,
                model=target_model,
                timeout_seconds=timeout_seconds,
                client=http_client,
            )
            ledger = TransactionalQuotaLedger(db, settings)
            router = ProviderRouter(
                settings,
                db,
                gemini=gemini,
                quota_ledger=ledger,
            )

            result: dict[str, Any] = {
                "mode": mode,
                "ok": False,
                "provider_execution_ok": False,
                "verification_status": "failed",
                "requested_model": target_model,
                "returned_model": None,
                "model_identity_match": False,
                "has_nonempty_output": False,
                "valid_structured_output": False,
                "usage_metadata_consistent": False,
                "usage_provenance": None,
                "tokens_used": 0,
                "input_tokens": None,
                "output_tokens": None,
                "error_type": None,
                "error_category": None,
                "http_status": None,
                "error_message": None,
                "transport_requests_sent": 0,
                "transport_requests_blocked": 0,
                "checks": {},
                "ledger": {},
            }

            resp_obj = None
            try:
                resp = router.generate(
                    SYNTHETIC_PROMPT,
                    post_id=seeded_post_id,
                    operation="reconciliation",
                    expect_json=True,
                    temperature=0.0,
                )
                resp_obj = resp
                result["provider_execution_ok"] = True
                result["http_status"] = gate.last_status_code
                returned_model = resp.returned_model or (
                    resp.raw.get("modelVersion") if isinstance(resp.raw, dict) else None
                )
                if isinstance(returned_model, str):
                    returned_model = returned_model.strip() or None
                else:
                    returned_model = None

                result["returned_model"] = returned_model
                result["model_identity_match"] = _is_model_version_match(target_model, returned_model)
                result["has_nonempty_output"] = bool(resp.text and resp.text.strip())
                result["finish_reason"] = _extract_finish_reason(resp.raw)
                result["valid_structured_output"] = _parse_strict_structured_output(resp.text)
                result["usage_metadata_consistent"] = _validate_usage_metadata_consistency(resp.raw)
                result["usage_provenance"] = resp.usage_provenance
                result["tokens_used"] = int(resp.tokens_used)
                result["input_tokens"] = resp.input_tokens
                result["output_tokens"] = resp.output_tokens
            except Exception as exc:
                result["error_type"] = type(exc).__name__
                result["error_category"] = getattr(exc, "error_category", None)
                result["http_status"] = getattr(exc, "status_code", None) or gate.last_status_code
                result["error_message"] = sanitize_error_message(str(exc), [api_key])
                result["ok"] = False
                result["verification_status"] = "failed"

            result["transport_requests_sent"] = gate.request_count
            result["transport_requests_blocked"] = gate.blocked_count
            ledger_snapshot = _read_ledger_snapshot(db)
            result["ledger"] = ledger_snapshot

            res_settled, usage_ok, event_ok = _evaluate_ledger_reconciliation(
                ledger_snapshot,
                target_model=target_model,
                tokens_used=result["tokens_used"],
                input_tokens=result["input_tokens"],
                output_tokens=result["output_tokens"],
            )

            checks = {
                "http_status_200": result["http_status"] == 200,
                "valid_response_structure": result["provider_execution_ok"],
                "normal_finish_reason": result.get("finish_reason") == "STOP",
                "nonempty_output": result["has_nonempty_output"],
                "valid_structured_json": result["valid_structured_output"],
                "model_identity_match": result["model_identity_match"],
                "usage_metadata_consistent": result["usage_metadata_consistent"],
                "usage_provenance_provider_reported": (
                    resp_obj is not None
                    and resp_obj.usage_provenance == "provider_reported"
                    and not getattr(resp_obj, "usage_is_estimated", False)
                ),
                "exactly_one_request_sent": gate.request_count == 1,
                "zero_blocked_requests": gate.blocked_count == 0,
                "reservation_settled": res_settled,
                "matching_usage_ledger_row": usage_ok,
                "matching_provider_event": event_ok,
            }
            result["checks"] = checks

            if all(checks.values()):
                result["ok"] = True
                result["verification_status"] = "verified"
            elif result["provider_execution_ok"]:
                result["ok"] = False
                if not checks["http_status_200"]:
                    result["verification_status"] = "failed"
                    result["error_category"] = result["error_category"] or "unexpected_http_status"
                    result["error_message"] = (
                        f"Unexpected HTTP status {result['http_status']} (expected 200)."
                    )
                elif not checks["model_identity_match"]:
                    result["verification_status"] = "failed"
                    result["error_category"] = result["error_category"] or "model_version_mismatch"
                    result["error_message"] = (
                        f"Requested model '{target_model}' but provider reported "
                        f"modelVersion='{result['returned_model']}'."
                    )
                elif not checks["normal_finish_reason"]:
                    result["verification_status"] = "failed"
                    result["error_category"] = result["error_category"] or "abnormal_finish_reason"
                    result["error_message"] = (
                        f"Abnormal candidate finishReason={result.get('finish_reason')!r} (expected 'STOP')."
                    )
                elif not checks["nonempty_output"]:
                    result["verification_status"] = "failed"
                    result["error_category"] = result["error_category"] or "empty_response"
                    result["error_message"] = "Provider returned empty text output."
                elif not checks["valid_structured_json"]:
                    result["verification_status"] = "failed"
                    result["error_category"] = result["error_category"] or "invalid_structured_output"
                    result["error_message"] = (
                        "Provider output was not a single strict JSON object with non-empty 'summary' and 'topic' fields."
                    )
                elif (
                    not checks["usage_metadata_consistent"]
                    or not checks["usage_provenance_provider_reported"]
                ):
                    result["verification_status"] = "incomplete"
                    result["error_category"] = result["error_category"] or "incomplete_or_inconsistent_usage"
                    result["error_message"] = (
                        "Provider execution succeeded, but usage metadata was missing, malformed, "
                        "estimated, or internally inconsistent."
                    )
                else:
                    result["verification_status"] = "incomplete"
                    result["error_category"] = result["error_category"] or "verification_incomplete"
                    result["error_message"] = (
                        "Provider execution succeeded, but one or more strict ledger/transport checks failed."
                    )
            return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Isolated one-shot Gemini probe harness (offline mock by default)."
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Execution mode (default: offline mock; live requires --confirm-single-live-request).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_TARGET_MODEL,
        help=f"Target Gemini model ID (default: {DEFAULT_TARGET_MODEL}).",
    )
    parser.add_argument(
        "--confirm-single-live-request",
        action="store_true",
        help="Explicit opt-in acknowledgement required for --mode live.",
    )
    args = parser.parse_args(argv)

    api_key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        if args.mode == "live"
        else "SYNTHETIC_OFFLINE_KEY"
    )
    summary = run_probe(
        mode=args.mode,
        target_model=args.model,
        api_key=api_key,
        confirm_single_live_request=args.confirm_single_live_request,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
