"""Offline regression tests for Phase 2B.2.3 one-shot harness and Gemini response validation."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from scripts.live_probe_phase2b2_3 import (  # noqa: E402
    DEFAULT_TARGET_MODEL,
    SingleRequestLimitExceeded,
    SingleRequestTransportGate,
    _evaluate_ledger_reconciliation,
    build_isolated_settings,
    run_probe,
)


def _ok_body(
    *,
    model_version: str | None = DEFAULT_TARGET_MODEL,
    text: str = '{"summary":"Library extends Saturday hours.","topic":"community"}',
    usage_metadata: dict | None = None,
    candidates: list | None = None,
) -> dict:
    payload: dict = {}
    if model_version is not None:
        payload["modelVersion"] = model_version
    if candidates is not None:
        payload["candidates"] = candidates
    else:
        payload["candidates"] = [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": "STOP",
            }
        ]
    if usage_metadata is not None:
        payload["usageMetadata"] = usage_metadata
    return payload


def test_probe_isolation_ignores_inherited_env_and_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "production_should_not_be_used.db"))
    monkeypatch.setenv("ENABLE_BACKGROUND_WORKER", "false")
    monkeypatch.setenv("LOCAL_ONLY_MODE", "true")
    monkeypatch.setenv("GEMINI_ADAPTIVE_ROUTING_ENABLED", "false")
    monkeypatch.setenv("GEMINI_ADAPTIVE_MAX_MODEL_ATTEMPTS", "5")
    monkeypatch.setenv("GEMINI_MODEL", "legacy-should-be-ignored")
    monkeypatch.setenv("MONTHLY_REQUEST_BUDGET", "9999")
    monkeypatch.setenv("MONTHLY_TOKEN_BUDGET", "9999999")

    settings = build_isolated_settings(tmp_path / "iso", api_key="TEST_KEY")
    assert settings.db_path.endswith("probe_isolated.db")
    assert settings.enable_background_worker is True
    assert settings.local_only_mode is False
    assert settings.gemini_adaptive_routing_enabled is True
    assert settings.gemini_adaptive_max_model_attempts == 1
    assert settings.gemini_model == DEFAULT_TARGET_MODEL
    assert settings.monthly_request_budget == 10
    assert settings.monthly_token_budget == 20_000


def test_probe_offline_valid_success():
    def _handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ok_body(
                usage_metadata={
                    "promptTokenCount": 40,
                    "candidatesTokenCount": 12,
                    "totalTokenCount": 52,
                }
            ),
        )

    res = run_probe(mode="offline", transport=httpx.MockTransport(_handler))
    assert res["ok"] is True
    assert res["requested_model"] == DEFAULT_TARGET_MODEL
    assert res["returned_model"] == DEFAULT_TARGET_MODEL
    assert res["model_identity_match"] is True
    assert res["has_nonempty_output"] is True
    assert res["usage_provenance"] == "provider_reported"
    assert res["tokens_used"] == 52
    assert res["input_tokens"] == 40
    assert res["output_tokens"] == 12
    assert res["transport_requests_sent"] == 1
    assert res["transport_requests_blocked"] == 0

    reservations = res["ledger"]["reservations"]
    assert len(reservations) == 1
    assert reservations[0]["state"] == "settled"
    assert reservations[0]["usage_provenance"] == "provider_reported"
    assert reservations[0]["actual_total_tokens"] == 52

    assert len(res["ledger"]["usage_ledger"]) == 1
    assert res["ledger"]["usage_ledger"][0]["usage_provenance"] == "provider_reported"
    assert len(res["ledger"]["provider_call_events"]) == 1
    assert res["ledger"]["provider_call_events"][0]["outcome"] == "success"


def test_probe_offline_model_version_mismatch_fails():
    # Different model name (e.g. requested 2.5-flash, returned 3.5-flash-lite) must fail explicitly.
    res = run_probe(
        mode="offline",
        target_model="gemini-2.5-flash",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json=_ok_body(
                    model_version="gemini-3.5-flash-lite",
                    usage_metadata={
                        "promptTokenCount": 40,
                        "candidatesTokenCount": 12,
                        "totalTokenCount": 52,
                    },
                ),
            )
        ),
    )
    assert res["ok"] is False
    assert res["model_identity_match"] is False
    assert res["requested_model"] == "gemini-2.5-flash"
    assert res["returned_model"] == "gemini-3.5-flash-lite"
    assert res["error_category"] == "model_version_mismatch"
    assert res["transport_requests_sent"] == 1
    # Transmitted call remains conservatively settled once in ledger.
    assert res["ledger"]["reservations"][0]["state"] == "settled"
    assert res["ledger"]["reservations"][0]["actual_total_tokens"] == 52


def test_probe_offline_empty_candidates_rejected_without_retry():
    def _handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ok_body(
                candidates=[],
                usage_metadata={
                    "promptTokenCount": 20,
                    "candidatesTokenCount": 0,
                    "totalTokenCount": 20,
                },
            ),
        )

    res = run_probe(mode="offline", transport=httpx.MockTransport(_handler))
    assert res["ok"] is False
    assert res["error_category"] == "empty_response"
    assert res["http_status"] == 200
    assert res["transport_requests_sent"] == 1
    assert len(res["ledger"]["reservations"]) == 1
    assert res["ledger"]["reservations"][0]["state"] == "failed"
    assert res["ledger"]["reservations"][0]["error_category"] == "empty_response"
    assert len(res["ledger"]["usage_ledger"]) == 0
    assert len(res["ledger"]["provider_call_events"]) == 1
    assert res["ledger"]["provider_call_events"][0]["outcome"] == "failed"


def test_probe_offline_missing_and_malformed_usage_metadata():
    # Missing usageMetadata -> conservative estimate, never 0 tokens, never crash,
    # provider_execution_ok=True, verification_status="incomplete", ok=False.
    res_missing = run_probe(
        mode="offline",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=_ok_body(usage_metadata=None))),
    )
    assert res_missing["ok"] is False
    assert res_missing["provider_execution_ok"] is True
    assert res_missing["verification_status"] == "incomplete"
    assert res_missing["usage_provenance"] == "estimated"
    assert res_missing["usage_metadata_consistent"] is False
    assert res_missing["tokens_used"] > 0
    assert res_missing["ledger"]["reservations"][0]["state"] == "settled"
    assert res_missing["ledger"]["reservations"][0]["usage_provenance"] == "estimated"
    assert res_missing["transport_requests_sent"] == 1

    # Non-numeric usageMetadata -> must NOT raise ValueError; falls back to conservative estimate
    # and reports incomplete verification.
    res_bad = run_probe(
        mode="offline",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json=_ok_body(
                    usage_metadata={
                        "promptTokenCount": "not-a-number",
                        "candidatesTokenCount": {"bad": 1},
                        "totalTokenCount": "invalid",
                    }
                ),
            )
        ),
    )
    assert res_bad["ok"] is False
    assert res_bad["provider_execution_ok"] is True
    assert res_bad["verification_status"] == "incomplete"
    assert res_bad["usage_provenance"] == "estimated"
    assert res_bad["usage_metadata_consistent"] is False
    assert res_bad["tokens_used"] > 0
    assert res_bad["ledger"]["reservations"][0]["state"] == "settled"
    assert res_bad["ledger"]["reservations"][0]["usage_provenance"] == "estimated"
    assert res_bad["transport_requests_sent"] == 1


def test_probe_offline_inconsistent_token_totals_rejected_and_extra_categories_supported():
    # Codex reproduction: prompt=42, cand=14, total=1 MUST NOT be accepted as provider_reported.
    res_bad_total = run_probe(
        mode="offline",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json=_ok_body(
                    usage_metadata={
                        "promptTokenCount": 42,
                        "candidatesTokenCount": 14,
                        "totalTokenCount": 1,
                    }
                ),
            )
        ),
    )
    assert res_bad_total["ok"] is False
    assert res_bad_total["provider_execution_ok"] is True
    assert res_bad_total["verification_status"] == "incomplete"
    assert res_bad_total["usage_metadata_consistent"] is False
    assert res_bad_total["usage_provenance"] != "provider_reported"
    assert res_bad_total["tokens_used"] >= 56
    assert res_bad_total["ledger"]["reservations"][0]["state"] == "settled"
    assert res_bad_total["ledger"]["reservations"][0]["actual_total_tokens"] >= 56
    assert res_bad_total["transport_requests_sent"] == 1

    # Legitimate extra token category (thoughtsTokenCount) included in consistent total.
    res_extra = run_probe(
        mode="offline",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json=_ok_body(
                    usage_metadata={
                        "promptTokenCount": 42,
                        "candidatesTokenCount": 14,
                        "thoughtsTokenCount": 10,
                        "totalTokenCount": 66,
                    }
                ),
            )
        ),
    )
    assert res_extra["ok"] is True
    assert res_extra["verification_status"] == "verified"
    assert res_extra["usage_metadata_consistent"] is True
    assert res_extra["usage_provenance"] == "provider_reported"
    assert res_extra["tokens_used"] == 66
    assert res_extra["transport_requests_sent"] == 1


@pytest.mark.parametrize(
    "bad_text",
    [
        "Not valid JSON at all",
        '{"summary": "Only summary, missing topic"}',
        '{"summary": "   ", "topic": "community"}',
        '["not", "an", "object"]',
        '{"summary": "Library hours", "topic": "community"} trailing garbage',
        '[{"summary": "Library hours", "topic": "community"}',
    ],
)
def test_probe_offline_invalid_structured_output_fails(bad_text: str):
    res = run_probe(
        mode="offline",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json=_ok_body(
                    text=bad_text,
                    usage_metadata={
                        "promptTokenCount": 40,
                        "candidatesTokenCount": 10,
                        "totalTokenCount": 50,
                    },
                ),
            )
        ),
    )
    assert res["ok"] is False
    assert res["provider_execution_ok"] is True
    assert res["valid_structured_output"] is False
    assert res["verification_status"] == "failed"
    assert res["error_category"] == "invalid_structured_output"
    assert res["transport_requests_sent"] == 1
    assert res["ledger"]["reservations"][0]["state"] == "settled"


@pytest.mark.parametrize("finish_reason", ["MAX_TOKENS", "SAFETY", None])
def test_probe_offline_abnormal_finish_reason_rejected_without_retry(finish_reason: str | None):
    candidate: dict = {
        "content": {
            "role": "model",
            "parts": [{"text": '{"summary":"Library hours","topic":"community"}'}],
        }
    }
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason
    res = run_probe(
        mode="offline",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json=_ok_body(
                    candidates=[candidate],
                    usage_metadata={
                        "promptTokenCount": 40,
                        "candidatesTokenCount": 12,
                        "totalTokenCount": 52,
                    },
                ),
            )
        ),
    )
    assert res["ok"] is False
    assert res["provider_execution_ok"] is True
    assert res["checks"]["normal_finish_reason"] is False
    assert res["verification_status"] == "failed"
    assert res["error_category"] == "abnormal_finish_reason"
    assert res["transport_requests_sent"] == 1


def test_ledger_reconciliation_rejects_inconsistent_token_snapshots():
    base_snapshot = {
        "reservations": [
            {
                "state": "settled",
                "model_id": DEFAULT_TARGET_MODEL,
                "usage_provenance": "provider_reported",
                "actual_input_tokens": 42,
                "actual_output_tokens": 14,
                "actual_total_tokens": 56,
            }
        ],
        "usage_ledger": [
            {
                "provider": "gemini",
                "model": DEFAULT_TARGET_MODEL,
                "tokens_used": 56,
                "usage_provenance": "provider_reported",
            }
        ],
        "provider_call_events": [
            {
                "provider": "gemini",
                "model_id": DEFAULT_TARGET_MODEL,
                "outcome": "success",
                "http_status": 200,
                "actual_tokens": 56,
                "usage_provenance": "provider_reported",
            }
        ],
    }

    assert _evaluate_ledger_reconciliation(
        base_snapshot,
        target_model=DEFAULT_TARGET_MODEL,
        tokens_used=56,
        input_tokens=42,
        output_tokens=14,
    ) == (True, True, True)

    bad_res_total = {
        **base_snapshot,
        "reservations": [{**base_snapshot["reservations"][0], "actual_total_tokens": 1}],
    }
    assert _evaluate_ledger_reconciliation(
        bad_res_total,
        target_model=DEFAULT_TARGET_MODEL,
        tokens_used=56,
        input_tokens=42,
        output_tokens=14,
    ) == (False, True, True)

    bad_res_in = {
        **base_snapshot,
        "reservations": [{**base_snapshot["reservations"][0], "actual_input_tokens": 1}],
    }
    assert _evaluate_ledger_reconciliation(
        bad_res_in,
        target_model=DEFAULT_TARGET_MODEL,
        tokens_used=56,
        input_tokens=42,
        output_tokens=14,
    ) == (False, True, True)

    bad_res_out = {
        **base_snapshot,
        "reservations": [{**base_snapshot["reservations"][0], "actual_output_tokens": 1}],
    }
    assert _evaluate_ledger_reconciliation(
        bad_res_out,
        target_model=DEFAULT_TARGET_MODEL,
        tokens_used=56,
        input_tokens=42,
        output_tokens=14,
    ) == (False, True, True)

    bad_event_total = {
        **base_snapshot,
        "provider_call_events": [{**base_snapshot["provider_call_events"][0], "actual_tokens": 1}],
    }
    assert _evaluate_ledger_reconciliation(
        bad_event_total,
        target_model=DEFAULT_TARGET_MODEL,
        tokens_used=56,
        input_tokens=42,
        output_tokens=14,
    ) == (True, True, False)

    # Extra provider token categories (e.g. thoughtsTokenCount=10 -> total=66) stay reconciled.
    extra_snapshot = {
        "reservations": [{**base_snapshot["reservations"][0], "actual_total_tokens": 66}],
        "usage_ledger": [{**base_snapshot["usage_ledger"][0], "tokens_used": 66}],
        "provider_call_events": [{**base_snapshot["provider_call_events"][0], "actual_tokens": 66}],
    }
    assert _evaluate_ledger_reconciliation(
        extra_snapshot,
        target_model=DEFAULT_TARGET_MODEL,
        tokens_used=66,
        input_tokens=42,
        output_tokens=14,
    ) == (True, True, True)


@pytest.mark.parametrize(
    ("returned_model", "should_match"),
    [
        (DEFAULT_TARGET_MODEL, True),
        (f"{DEFAULT_TARGET_MODEL}-001", True),
        (f"{DEFAULT_TARGET_MODEL}-2026-12-01", True),
        (f"{DEFAULT_TARGET_MODEL}-preview", False),
        (f"{DEFAULT_TARGET_MODEL}-exp", False),
        (f"{DEFAULT_TARGET_MODEL}-other", False),
        ("gemini-2.5-flash", False),
    ],
)
def test_probe_offline_strict_model_identity_matching(returned_model: str, should_match: bool):
    res = run_probe(
        mode="offline",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json=_ok_body(
                    model_version=returned_model,
                    usage_metadata={
                        "promptTokenCount": 40,
                        "candidatesTokenCount": 12,
                        "totalTokenCount": 52,
                    },
                ),
            )
        ),
    )
    assert res["model_identity_match"] is should_match
    assert res["ok"] is should_match
    assert res["verification_status"] == ("verified" if should_match else "failed")
    if not should_match:
        assert res["error_category"] == "model_version_mismatch"
    assert res["transport_requests_sent"] == 1


def test_probe_offline_http_302_redirect_rejected_without_following():
    res = run_probe(
        mode="offline",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                302,
                headers={"Location": "https://example.invalid/redirected"},
                json=_ok_body(
                    usage_metadata={
                        "promptTokenCount": 40,
                        "candidatesTokenCount": 12,
                        "totalTokenCount": 52,
                    }
                ),
            )
        ),
    )
    assert res["ok"] is False
    assert res["provider_execution_ok"] is False
    assert res["verification_status"] == "failed"
    assert res["http_status"] == 302
    assert res["error_category"] == "unexpected_http_status"
    assert res["transport_requests_sent"] == 1
    assert res["ledger"]["reservations"][0]["state"] == "failed"
    assert len(res["ledger"]["usage_ledger"]) == 0


@pytest.mark.parametrize(
    ("status_code", "expected_category"),
    [
        (401, "auth_error"),
        (403, "billing_or_permission"),
        (404, "model_invalid"),
        (429, "rate_limit"),
        (503, "service_overload"),
    ],
)
def test_probe_offline_http_error_statuses(status_code: int, expected_category: str):
    def _handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"error": {"code": status_code, "message": f"Simulated HTTP {status_code}"}},
        )

    res = run_probe(mode="offline", transport=httpx.MockTransport(_handler))
    assert res["ok"] is False
    assert res["http_status"] == status_code
    assert res["error_category"] == expected_category
    assert res["transport_requests_sent"] == 1
    assert len(res["ledger"]["reservations"]) == 1
    assert res["ledger"]["reservations"][0]["state"] == "failed"
    assert res["ledger"]["reservations"][0]["http_status"] == status_code
    assert len(res["ledger"]["usage_ledger"]) == 0
    assert len(res["ledger"]["provider_call_events"]) == 1


def test_probe_offline_network_timeout():
    def _handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Simulated read timeout", request=request)

    res = run_probe(mode="offline", transport=httpx.MockTransport(_handler))
    assert res["ok"] is False
    assert res["error_category"] == "timeout_or_network"
    assert res["transport_requests_sent"] == 1
    assert res["ledger"]["reservations"][0]["state"] == "failed"
    assert res["ledger"]["reservations"][0]["error_category"] == "timeout_or_network"


def test_single_request_transport_gate_blocks_second_attempt():
    calls = 0

    def _handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"ok": True})

    gate = SingleRequestTransportGate(httpx.MockTransport(_handler), max_requests=1)
    with httpx.Client(transport=gate, follow_redirects=False) as client:
        resp1 = client.post("https://example.invalid/one")
        assert resp1.status_code == 200
        with pytest.raises(SingleRequestLimitExceeded):
            client.post("https://example.invalid/two")

    assert calls == 1
    assert gate.request_count == 1
    assert gate.blocked_count == 1


def test_probe_live_mode_refused_without_explicit_confirmation():
    with pytest.raises(RuntimeError, match="confirm-single-live-request"):
        run_probe(mode="live", api_key="FAKE_NOT_USED", confirm_single_live_request=False)
