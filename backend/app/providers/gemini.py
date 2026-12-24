"""Gemini API free-tier provider via REST (supports text and multimodal vision)."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, Callable
import httpx

from app.providers.base import (
    LLMProvider,
    LLMResponse,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
    estimate_input_tokens,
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
        preflight_check: Callable[[], None] | None = None,
        model_override: str | None = None,
    ) -> LLMResponse:
        if not self.api_key:
            raise ProviderUnavailableError("GEMINI_API_KEY is not configured")

        target_model = (model_override or self.model or "").strip() or self.model
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{target_model}:generateContent"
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

        if preflight_check is not None:
            preflight_check()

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

        if resp.status_code >= 400:
            self._raise_for_gemini_error(resp)
        if resp.status_code != 200:
            raise ProviderError(
                f"Gemini returned unexpected HTTP status {resp.status_code} (expected 200).",
                status_code=resp.status_code,
                error_category="unexpected_http_status",
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                "Gemini returned HTTP 200 with invalid JSON payload.",
                status_code=resp.status_code,
                error_category="invalid_response",
            ) from exc

        if not isinstance(data, dict):
            raise ProviderError(
                "Gemini returned HTTP 200 with non-object JSON payload.",
                status_code=resp.status_code,
                error_category="invalid_response",
            )

        raw_mv = data.get("modelVersion")
        returned_model = raw_mv.strip() if isinstance(raw_mv, str) and raw_mv.strip() else None

        raw_candidates = data.get("candidates")
        candidates = raw_candidates if isinstance(raw_candidates, list) else []
        text = ""
        if candidates and isinstance(candidates[0], dict):
            content = candidates[0].get("content")
            parts = content.get("parts") if isinstance(content, dict) and isinstance(content.get("parts"), list) else []
            text = "".join(
                p.get("text", "")
                for p in parts
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            )

        if not candidates or not text.strip():
            raise ProviderError(
                "Gemini returned HTTP 200 with empty candidates or empty text output.",
                status_code=resp.status_code,
                error_category="empty_response",
            )

        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        raw_prompt = usage.get("promptTokenCount")
        raw_cand = usage.get("candidatesTokenCount")
        raw_total = usage.get("totalTokenCount")
        raw_thoughts = usage.get("thoughtsTokenCount")
        raw_tool_use = usage.get("toolUsePromptTokenCount")

        prompt_tokens = self._parse_nonneg_int(raw_prompt)
        cand_tokens = self._parse_nonneg_int(raw_cand)
        total_tokens = self._parse_nonneg_int(raw_total)
        thoughts_tokens = self._parse_nonneg_int(raw_thoughts)
        tool_use_tokens = self._parse_nonneg_int(raw_tool_use)
        has_malformed_usage = (
            (raw_prompt is not None and prompt_tokens is None)
            or (raw_cand is not None and cand_tokens is None)
            or (raw_total is not None and total_tokens is None)
            or (raw_thoughts is not None and thoughts_tokens is None)
            or (raw_tool_use is not None and tool_use_tokens is None)
        )

        extra_tokens = (thoughts_tokens or 0) + (tool_use_tokens or 0)
        component_sum = (prompt_tokens or 0) + (cand_tokens or 0) + extra_tokens
        has_inconsistent_total = (
            total_tokens is not None
            and (prompt_tokens is not None or cand_tokens is not None or extra_tokens > 0)
            and total_tokens < component_sum
        )

        est_in = estimate_input_tokens(prompt, system_prompt, image_paths)
        est_out = estimate_input_tokens(text) if text else 0
        if (
            total_tokens is not None
            and total_tokens > 0
            and not has_malformed_usage
            and not has_inconsistent_total
        ):
            tokens = total_tokens
            has_both = prompt_tokens is not None and cand_tokens is not None
            usage_estimated = not has_both
            usage_provenance = "provider_reported" if has_both else "partially_estimated"
            if prompt_tokens is None and cand_tokens is not None:
                prompt_tokens = max(0, tokens - cand_tokens - extra_tokens)
            elif cand_tokens is None and prompt_tokens is not None:
                cand_tokens = max(0, tokens - prompt_tokens - extra_tokens)
            elif prompt_tokens is None and cand_tokens is None:
                prompt_tokens = est_in
                cand_tokens = max(0, tokens - est_in - extra_tokens)
        elif (
            prompt_tokens is not None
            and cand_tokens is not None
            and (prompt_tokens + cand_tokens + extra_tokens) > 0
            and not has_malformed_usage
            and not has_inconsistent_total
        ):
            tokens = prompt_tokens + cand_tokens + extra_tokens
            usage_estimated = False
            usage_provenance = "provider_reported"
        else:
            # Missing, malformed, or inconsistent usageMetadata must NEVER raise ValueError,
            # silently become 0 tokens, or claim provider_reported provenance.
            has_any_valid_field = prompt_tokens is not None or cand_tokens is not None
            prompt_tokens = prompt_tokens if prompt_tokens is not None else est_in
            cand_tokens = cand_tokens if cand_tokens is not None else est_out
            tokens = max(1, prompt_tokens + cand_tokens + extra_tokens)
            if total_tokens is not None and total_tokens > tokens:
                tokens = total_tokens
            usage_estimated = True
            usage_provenance = "partially_estimated" if has_any_valid_field else "estimated"

        parsed = extract_json_from_text(text) if expect_json else None

        return LLMResponse(
            text=text,
            provider=self.name,
            model=target_model,
            tokens_used=tokens,
            input_tokens=prompt_tokens,
            output_tokens=cand_tokens,
            usage_is_estimated=usage_estimated,
            usage_provenance=usage_provenance,
            returned_model=returned_model,
            parsed_json=parsed,
            raw=data,
        )

    @staticmethod
    def _parse_nonneg_int(val: Any) -> int | None:
        if isinstance(val, bool) or val is None:
            return None
        if isinstance(val, int):
            return val if val >= 0 else None
        if isinstance(val, float):
            return int(val) if val.is_integer() and val >= 0 else None
        if isinstance(val, str):
            s = val.strip()
            if s.isdigit():
                return int(s)
        return None

    @staticmethod
    def _parse_retry_delay_seconds(raw_delay: Any) -> float | None:
        if raw_delay is None:
            return None
        if isinstance(raw_delay, (int, float)):
            return max(0.0, float(raw_delay))
        text = str(raw_delay).strip()
        if not text:
            return None
        import re

        m_ms = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)ms", text, re.IGNORECASE)
        if m_ms:
            return max(0.001, float(m_ms.group(1)) / 1000.0)
        m_hms = re.fullmatch(r"(?:([0-9]+)h)?(?:([0-9]+)m)?(?:([0-9]+(?:\.[0-9]+)?)s)?", text, re.IGNORECASE)
        if m_hms and any(m_hms.groups()):
            hours = float(m_hms.group(1) or 0)
            minutes = float(m_hms.group(2) or 0)
            secs = float(m_hms.group(3) or 0)
            return max(0.0, hours * 3600.0 + minutes * 60.0 + secs)
        try:
            return max(0.0, float(text))
        except ValueError:
            return None

    def _raise_for_gemini_error(self, resp: httpx.Response) -> None:
        safe_body = sanitize_error_message(resp.text[:300], [self.api_key])
        err_obj: dict[str, Any] = {}
        try:
            parsed_body = resp.json()
            if isinstance(parsed_body, dict) and isinstance(parsed_body.get("error"), dict):
                err_obj = parsed_body["error"]
        except ValueError:
            err_obj = {}

        rpc_status = str(err_obj.get("status") or "").upper()
        api_msg = sanitize_error_message(str(err_obj.get("message") or ""), [self.api_key])
        details = err_obj.get("details") if isinstance(err_obj.get("details"), list) else []

        retry_after: float | None = None
        raw_header_ra = resp.headers.get("Retry-After")
        if raw_header_ra:
            retry_after = self._parse_retry_delay_seconds(raw_header_ra)

        quota_ids: list[str] = []
        quota_metrics: list[str] = []
        error_reasons: list[str] = []
        for detail in details:
            if not isinstance(detail, dict):
                continue
            dtype = str(detail.get("@type") or "")
            if "RetryInfo" in dtype:
                parsed_delay = self._parse_retry_delay_seconds(detail.get("retryDelay"))
                if parsed_delay is not None:
                    retry_after = parsed_delay
            elif "QuotaFailure" in dtype:
                raw_violations = detail.get("violations")
                if not isinstance(raw_violations, list) or len(raw_violations) == 0:
                    quota_metrics.append("unknown_quota_violation")
                    continue
                for viol in raw_violations:
                    if not isinstance(viol, dict):
                        quota_metrics.append("unknown_quota_violation")
                        continue
                    raw_qid = viol.get("quotaId")
                    raw_qmet = viol.get("quotaMetric")
                    invalid_type = (
                        (raw_qid is not None and not isinstance(raw_qid, str))
                        or (raw_qmet is not None and not isinstance(raw_qmet, str))
                    )
                    if invalid_type:
                        quota_metrics.append("unknown_quota_violation")
                        continue
                    q_id = raw_qid.strip() if isinstance(raw_qid, str) else ""
                    q_met = raw_qmet.strip() if isinstance(raw_qmet, str) else ""
                    if not q_id and not q_met:
                        # Unidentified/description-only violation: preserve unknown-scope sentinel
                        # without logging raw provider descriptions or request content.
                        quota_metrics.append("unknown_quota_violation")
                        continue
                    if q_id:
                        quota_ids.append(q_id)
                    if q_met:
                        quota_metrics.append(q_met)
            elif "ErrorInfo" in dtype:
                if detail.get("reason"):
                    error_reasons.append(str(detail["reason"]).upper())

        summary_msg = api_msg or safe_body
        lower = f"{summary_msg} {' '.join(quota_ids)} {' '.join(quota_metrics)}".lower()

        if (
            resp.status_code == 401
            or rpc_status == "UNAUTHENTICATED"
            or "API_KEY_INVALID" in error_reasons
            or "api key not valid" in lower
            or "invalid api key" in lower
        ):
            raise ProviderError(
                f"Gemini authentication failed ({resp.status_code}): {summary_msg[:260]}",
                status_code=resp.status_code,
                error_category="auth_error",
                requires_manual_action=True,
            )

        if resp.status_code == 429 or rpc_status == "RESOURCE_EXHAUSTED":
            is_daily = any(
                "perday" in q.lower() or "per_day" in q.lower() or "rpd" in q.lower() or "daily" in q.lower()
                for q in [*quota_ids, *quota_metrics]
            ) or ("per day" in lower or "daily" in lower)
            is_minute = any("perminute" in q.lower() or "per_minute" in q.lower() for q in [*quota_ids, *quota_metrics])
            if is_daily:
                cat = "daily_quota_exhausted"
                eff_retry = retry_after if retry_after is not None else 3600.0
            elif is_minute:
                cat = "rate_limit"
                eff_retry = retry_after if retry_after is not None else 60.0
            elif "quota" in lower or quota_ids or quota_metrics:
                cat = "quota_exhausted"
                eff_retry = retry_after if retry_after is not None else 300.0
            else:
                cat = "rate_limit"
                eff_retry = retry_after if retry_after is not None else 30.0
            all_metrics = tuple(dict.fromkeys([*quota_ids, *quota_metrics]))
            raise RateLimitError(
                f"Gemini quota/rate limit ({resp.status_code}, {cat}): {summary_msg[:260]}",
                retry_after=eff_retry,
                status_code=resp.status_code,
                error_category=cat,
                quota_metric=(all_metrics[0] if all_metrics else None),
                quota_metrics=all_metrics or None,
            )

        if resp.status_code == 403 or rpc_status == "PERMISSION_DENIED":
            raise ProviderUnavailableError(
                f"Gemini permission/billing denied ({resp.status_code}): {summary_msg[:260]}",
                status_code=resp.status_code,
                error_category="billing_or_permission",
                requires_manual_action=True,
            )

        if resp.status_code == 404 or rpc_status == "NOT_FOUND":
            raise ProviderError(
                f"Gemini model unavailable ({resp.status_code}): {summary_msg[:260]}",
                status_code=resp.status_code,
                error_category="model_invalid",
                requires_manual_action=True,
            )

        if resp.status_code == 503 or rpc_status == "UNAVAILABLE":
            raise ProviderUnavailableError(
                f"Gemini service overload ({resp.status_code}): {summary_msg[:260]}",
                status_code=resp.status_code,
                error_category="service_overload",
                retry_after=retry_after if retry_after is not None else 60.0,
            )

        cat = "bad_request" if resp.status_code == 400 else "provider_error"
        raise ProviderError(
            f"Gemini error ({resp.status_code}): {summary_msg[:260]}",
            status_code=resp.status_code,
            error_category=cat,
        )
