"""Separate fact-check pass for posts with checkable factual claims."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Callable, Literal, Sequence
from urllib.parse import urlsplit, urlunsplit

from app.config import Settings
from app.containment import AnalysisDispatchBlockedError, ensure_analysis_dispatch_allowed
from app.db import StaleLeaseError, utc_now_iso
from app.logging_setup import get_stage_logger
from app.privacy import (
    OutboundPrivacyPolicy,
    PrivacyRevokedMidRunError,
    StaleEvidenceMidRunError,
    classify_post_privacy,
    ensure_outbound_dispatch_authorized,
    resolve_outbound_privacy_policy,
    sanitize_outbound_text,
    sanitize_search_query_detailed,
)
from app.providers.base import (
    BudgetExceededError,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
    classify_provider_failure,
    extract_json_from_text,
)
from app.providers.router import ProviderRouter


_PROPAGATING_CATEGORIES = frozenset(
    {
        "daily_quota_exhausted",
        "quota_exhausted",
        "rate_limit",
        "auth_error",
        "billing_or_permission",
        "model_invalid",
        "service_overload",
        "budget_exceeded",
        "timeout_or_network",
    }
)

OPINION_MARKERS = (
    "i think",
    "in my opinion",
    "best ever",
    "worst ever",
    "my favorite",
    "feels like",
    "should be",
)


def is_opinion_not_claim(text: str) -> bool:
    low = text.strip().lower()
    if not low:
        return True
    return any(m in low for m in OPINION_MARKERS) and not bool(re.search(r"\d{2,}|%|study|report|percent", low))


class SearchError(RuntimeError):
    """Base typed exception for web search failures (never includes private claims/queries)."""

    def __init__(self, message: str, *, error_category: str = "search_service_unavailable") -> None:
        self.error_category = error_category
        super().__init__(message)


class SearchTimeoutError(SearchError):
    def __init__(self, message: str = "Web search timed out") -> None:
        super().__init__(message, error_category="search_timeout")


class SearchRateLimitError(SearchError):
    def __init__(self, message: str = "Web search rate-limited") -> None:
        super().__init__(message, error_category="search_rate_limit")


class SearchDependencyError(SearchError):
    def __init__(self, message: str = "Web search dependency unavailable") -> None:
        super().__init__(message, error_category="search_dependency_missing")


class SearchMalformedResponseError(SearchError):
    def __init__(self, message: str = "Web search returned a malformed response") -> None:
        super().__init__(message, error_category="search_malformed_response")


class SearchServiceError(SearchError):
    def __init__(self, message: str = "Web search service unavailable") -> None:
        super().__init__(message, error_category="search_service_unavailable")


class SearchDisabledError(SearchError):
    def __init__(self, message: str = "Web search disabled in local-only mode") -> None:
        super().__init__(message, error_category="search_disabled")


SearchOutcomeStatus = Literal[
    "ok_results",
    "ok_empty",
    "timeout",
    "rate_limited",
    "service_unavailable",
    "dependency_missing",
    "malformed_response",
    "disabled",
]


@dataclass(frozen=True)
class SearchOutcome:
    status: SearchOutcomeStatus
    results: list[dict[str, str]]
    error_category: str | None = None


def _classify_search_exception(exc: Exception) -> SearchError:
    if isinstance(exc, SearchError):
        return exc
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return SearchDependencyError()
    if isinstance(exc, TimeoutError):
        return SearchTimeoutError()
    if isinstance(exc, json.JSONDecodeError):
        return SearchMalformedResponseError()
    name_l = type(exc).__name__.lower()
    msg_l = str(exc).lower()
    if "timeout" in name_l or "timed out" in msg_l or "timeout" in msg_l:
        return SearchTimeoutError()
    if "ratelimit" in name_l or "rate limit" in msg_l or "429" in msg_l or "too many requests" in msg_l or "202 ratelimit" in msg_l:
        return SearchRateLimitError()
    return SearchServiceError()


def _is_valid_external_http_url(url: str) -> bool:
    if not url or len(url) > 2000:
        return False
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        return False
    try:
        parsed = urlsplit(url)
        _ = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname or not parsed.netloc:
        return False
    if hostname.startswith(".") or hostname.endswith(".") or ".." in hostname:
        return False
    if "." not in hostname and ":" not in hostname:
        return False
    return True


def _canonical_search_url_key(url: str) -> str:
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = f":{parsed.port}" if parsed.port else ""
    netloc = f"{host}{port}"
    path = parsed.path or "/"
    return urlunsplit((scheme, netloc, path, parsed.query, ""))


def _is_legitimate_ddgs_no_results_exception(exc: Exception, ddgs_module: Any) -> bool:
    """
    In ddgs>=9.x, DDGS._search_sync raises exact DDGSException("No results found.") when all
    search engines complete cleanly with zero hits. Never match TimeoutException,
    RatelimitException, generic RuntimeError, or error messages merely mentioning "no results".
    """
    exc_type = type(exc)
    is_exact_ddgs_base = False
    ddgs_exc_cls = getattr(ddgs_module, "DDGSException", None)
    if ddgs_exc_cls is None:
        try:
            from ddgs.exceptions import DDGSException as real_ddgs_exc_cls  # type: ignore

            ddgs_exc_cls = real_ddgs_exc_cls
        except Exception:
            ddgs_exc_cls = None
    if ddgs_exc_cls is not None and exc_type is ddgs_exc_cls:
        is_exact_ddgs_base = True
    elif exc_type.__name__ == "DDGSException" and exc_type.__module__.startswith("ddgs"):
        is_exact_ddgs_base = True

    if not is_exact_ddgs_base:
        return False
    msg = str(exc).strip().lower()
    return msg in ("no results found", "no results found.")


def _normalize_search_items(raw_items: Any) -> list[dict[str, str]]:
    if raw_items is None or isinstance(raw_items, (str, bytes, dict)):
        raise SearchMalformedResponseError()
    try:
        materialized = list(raw_items)
    except (TypeError, ValueError) as exc:
        raise SearchMalformedResponseError() from exc

    normalized: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in materialized:
        if not isinstance(item, dict):
            raise SearchMalformedResponseError()
        raw_url = item.get("href") if item.get("href") is not None else item.get("url")
        if raw_url is not None and not isinstance(raw_url, str):
            raise SearchMalformedResponseError()

        raw_title = item.get("title")
        if raw_title is not None and not isinstance(raw_title, str):
            raise SearchMalformedResponseError()

        raw_snippet = item.get("body") if item.get("body") is not None else item.get("snippet")
        if raw_snippet is not None and not isinstance(raw_snippet, str):
            raise SearchMalformedResponseError()

        url_s = (raw_url or "").strip()
        if not _is_valid_external_http_url(url_s):
            continue

        dedup_key = _canonical_search_url_key(url_s)
        if dedup_key in seen_urls:
            continue
        seen_urls.add(dedup_key)

        clean_title = " ".join((raw_title or "").split())[:300]
        clean_snippet = " ".join((raw_snippet or "").split())[:600]
        normalized.append(
            {
                "title": clean_title,
                "url": url_s[:2000],
                "snippet": clean_snippet,
            }
        )
    if materialized and not normalized:
        raise SearchMalformedResponseError()
    return normalized


def search_web_ddgs(
    query: str,
    max_results: int = 4,
    *,
    local_only_mode: bool = False,
) -> list[dict[str, str]]:
    """
    Free web search using DuckDuckGo (ddgs).
    Handles ddgs 9.x legitimate DDGSException("No results found.") as [] while raising
    typed SearchError subclasses on dependency, timeout, rate-limit, service, disabled,
    or malformed-response failures.
    """
    if local_only_mode:
        raise SearchDisabledError()
    try:
        import ddgs as ddgs_module  # type: ignore

        ddgs_cls = getattr(ddgs_module, "DDGS", None)
        if ddgs_cls is None:
            raise SearchDependencyError()
    except ImportError as exc:
        raise SearchDependencyError() from exc

    try:
        with ddgs_cls() as client:
            raw_items = client.text(query, max_results=max_results)
    except Exception as exc:
        if _is_legitimate_ddgs_no_results_exception(exc, ddgs_module):
            return []
        raise _classify_search_exception(exc) from exc

    return _normalize_search_items(raw_items)


def execute_web_search(
    query: str,
    *,
    local_only_mode: bool = False,
    max_results: int = 4,
    search_fn: Callable[[str], Any] | None = None,
) -> SearchOutcome:
    """Executes web search via default DDGS adapter or test double and returns explicit SearchOutcome."""
    if local_only_mode and search_fn is None:
        return SearchOutcome(status="disabled", results=[], error_category="search_disabled")

    try:
        if search_fn is not None:
            raw = search_fn(query)
        else:
            raw = search_web_ddgs(query, max_results=max_results, local_only_mode=local_only_mode)

        if isinstance(raw, SearchOutcome):
            return raw
        results = _normalize_search_items(raw)
        return SearchOutcome(
            status="ok_results" if results else "ok_empty",
            results=results,
        )
    except Exception as exc:
        typed = _classify_search_exception(exc)
        status_map: dict[str, SearchOutcomeStatus] = {
            "search_timeout": "timeout",
            "search_rate_limit": "rate_limited",
            "search_dependency_missing": "dependency_missing",
            "search_malformed_response": "malformed_response",
            "search_disabled": "disabled",
            "search_service_unavailable": "service_unavailable",
        }
        return SearchOutcome(
            status=status_map.get(typed.error_category, "service_unavailable"),
            results=[],
            error_category=typed.error_category,
        )


def evaluate_fact_check_pass(
    router: ProviderRouter,
    post: dict[str, Any],
    claims: list[str],
    *,
    local_only_mode: bool = False,
    settings: Settings | None = None,
    restricted_evidence_texts: Sequence[str] = (),
    search_fn: Callable[[str], Any] | None = None,
    expected_privacy_revision: int | None = None,
    expected_evidence_revision: int | None = None,
    job_lease: Any = None,
    similar_post_dependencies: Sequence[dict[str, Any]] = (),
) -> tuple[list[dict[str, Any]], str, bool]:
    """
    Fact-checks extracted factual claims in a separate pass and reports
    (results, status, has_transient_failures).
    - Ignores pure opinions.
    - NEVER includes user_note, user_reason, or private/restricted derived evidence.
    - Never returns 'checked' when zero claims were evaluated.
    - Distinguishes empty/unusable sanitized queries and privacy exclusions from search failures.
    """
    post_id = post.get("id")
    log = get_stage_logger("factcheck", post_id=post_id)

    checkable = [c.strip() for c in claims if c and not is_opinion_not_claim(c)]
    if not checkable:
        return [], "not_applicable", False

    eff_settings = settings or getattr(router, "settings", None)
    eff_policy = resolve_outbound_privacy_policy(eff_settings)
    post_privacy = classify_post_privacy(post, settings=eff_settings, policy=eff_policy)

    if (local_only_mode or post_privacy.local_only_mode) and search_fn is None:
        log.info("LOCAL_ONLY_MODE enabled; skipping external fact-check web search")
        return [], "skipped_local_only", False

    if post_privacy.private_post_restricted:
        log.info("Private post privacy restriction active; withholding external fact-check")
        return [], "skipped_privacy_restricted", False

    ensure_analysis_dispatch_allowed(router.db, router.settings, operation="factcheck_pass")
    require_strict = bool(
        expected_privacy_revision is not None
        or expected_evidence_revision is not None
        or job_lease is not None
    )
    if eff_settings is not None:
        ensure_outbound_dispatch_authorized(
            router.db,
            eff_settings,
            post_id=str(post_id) if post_id else None,
            expected_privacy_revision=expected_privacy_revision,
            expected_evidence_revision=expected_evidence_revision,
            job_lease=job_lease,
            operation="factcheck_pass",
            similar_post_dependencies=similar_post_dependencies,
            require_post_record=require_strict,
        )

    derived_restricted: list[str] = [str(x) for x in restricted_evidence_texts if str(x or "").strip()]
    if post_privacy.derived_media_evidence_restricted:
        derived_restricted.extend(
            x
            for x in (
                str(post.get("ocr_text") or ""),
                str(post.get("transcript") or ""),
                *[str(v or "") for v in (post.get("visual_descriptions") or [])],
            )
            if x.strip()
        )

    results: list[dict[str, Any]] = []
    success_count = 0
    failed_count = 0
    search_unavailable_count = 0
    search_malformed_count = 0
    excluded_privacy_count = 0
    unusable_query_count = 0

    for idx, claim in enumerate(checkable[:5]):
        live_post = (router.db.get_post(str(post_id)) if post_id and getattr(router, "db", None) is not None else None) or post
        if eff_settings is not None and (post_id or similar_post_dependencies or require_strict):
            ensure_outbound_dispatch_authorized(
                router.db,
                eff_settings,
                post_id=str(post_id) if post_id else None,
                expected_privacy_revision=expected_privacy_revision,
                expected_evidence_revision=expected_evidence_revision,
                job_lease=job_lease,
                operation="web_search",
                similar_post_dependencies=similar_post_dependencies,
                require_post_record=require_strict,
            )
        live_priv = classify_post_privacy(live_post, settings=eff_settings, policy=eff_policy)
        claim_restricted_pool = list(derived_restricted)
        if live_priv.derived_media_evidence_restricted:
            claim_restricted_pool.extend(
                x
                for x in (
                    str(live_post.get("ocr_text") or ""),
                    str(live_post.get("transcript") or ""),
                    *[str(v or "") for v in (live_post.get("visual_descriptions") or [])],
                )
                if x.strip() and x not in claim_restricted_pool
            )

        search_query, skip_reason = sanitize_search_query_detailed(
            claim,
            live_post,
            policy=eff_policy,
            restricted_evidence_texts=claim_restricted_pool,
        )
        if not search_query:
            if skip_reason == "excluded_privacy":
                excluded_privacy_count += 1
            else:
                unusable_query_count += 1
            log.info(
                "Fact-check claim excluded before outbound search",
                extra={"claim_index": idx, "skip_reason": skip_reason or "empty_or_unusable_query"},
            )
            continue

        if eff_settings is not None and (post_id or similar_post_dependencies or require_strict):
            ensure_outbound_dispatch_authorized(
                router.db,
                eff_settings,
                post_id=str(post_id) if post_id else None,
                expected_privacy_revision=expected_privacy_revision,
                expected_evidence_revision=expected_evidence_revision,
                job_lease=job_lease,
                operation="web_search",
                similar_post_dependencies=similar_post_dependencies,
                require_post_record=require_strict,
            )
        outcome = execute_web_search(
            search_query,
            local_only_mode=local_only_mode,
            max_results=4,
            search_fn=search_fn,
        )
        if outcome.status not in ("ok_results", "ok_empty"):
            if outcome.status == "malformed_response":
                search_malformed_count += 1
            else:
                search_unavailable_count += 1
            log.warning(
                "Web search failed for claim",
                extra={
                    "claim_index": idx,
                    "search_status": outcome.status,
                    "error_category": outcome.error_category,
                },
            )
            if outcome.status in ("rate_limited", "dependency_missing", "disabled"):
                break
            continue

        sources = outcome.results
        if outcome.status == "ok_empty" or not sources:
            success_count += 1
            results.append(
                {
                    "claim": claim,
                    "verdict": "unverifiable",
                    "explanation": "No corroborating or refuting web sources retrieved.",
                    "sources": [],
                    "checked_at": utc_now_iso(),
                }
            )
            continue

        privacy_policy = eff_policy
        safe_claim = search_query
        sources_text = "\n".join(
            f"- [{sanitize_outbound_text(s.get('title', 'Source'), policy=privacy_policy, max_chars=160)}]({s.get('url', '')}): "
            f"{sanitize_outbound_text(s.get('snippet', ''), policy=privacy_policy, max_chars=320)}"
            for s in sources[:4]
        )
        # Deliberately excludes user_note and user_reason
        prompt = (
            f"Evaluate claim against the retrieved web search sources.\n"
            f"Claim: {safe_claim}\n\n"
            f"Retrieved sources:\n{sources_text}\n\n"
            f'Return STRICT JSON: {{"verdict": "supported" | "disputed" | "unverifiable", "explanation": "brief reason citing sources"}}'
        )
        system_prompt = (
            "You are a neutral fact-check assistant, not a judge. Base your verdict strictly on the provided sources. "
            "If sources are inconclusive or conflict without clear proof, return 'unverifiable'."
        )

        try:
            if eff_settings is not None and (post_id or similar_post_dependencies or require_strict):
                ensure_outbound_dispatch_authorized(
                    router.db,
                    eff_settings,
                    post_id=str(post_id) if post_id else None,
                    expected_privacy_revision=expected_privacy_revision,
                    expected_evidence_revision=expected_evidence_revision,
                    job_lease=job_lease,
                    operation="factcheck_evaluation",
                    similar_post_dependencies=similar_post_dependencies,
                    require_post_record=require_strict,
                )
            resp = router.generate(
                prompt,
                post_id=post_id,
                operation="factcheck_evaluation",
                system_prompt=system_prompt,
                expect_json=True,
                temperature=0.0,
                expected_privacy_revision=expected_privacy_revision,
                expected_evidence_revision=expected_evidence_revision,
                job_lease=job_lease,
                similar_post_dependencies=similar_post_dependencies,
                require_post_record=require_strict,
            )
        except (
            AnalysisDispatchBlockedError,
            PrivacyRevokedMidRunError,
            StaleEvidenceMidRunError,
            StaleLeaseError,
            RateLimitError,
            BudgetExceededError,
            ProviderUnavailableError,
        ) as exc:
            log.warning(
                "Fact-check aborted on provider/containment error",
                extra={"claim_index": idx, "error_type": type(exc).__name__, "error_category": getattr(exc, "error_category", None)},
            )
            raise
        except ProviderError as exc:
            cat = str(classify_provider_failure(exc)["category"])
            if cat in _PROPAGATING_CATEGORIES or getattr(exc, "requires_manual_action", False):
                log.warning(
                    "Fact-check aborted on provider containment error",
                    extra={"claim_index": idx, "error_category": cat},
                )
                raise
            failed_count += 1
            log.warning(
                "Fact-check provider request failed",
                extra={"claim_index": idx, "error_category": cat},
            )
            continue
        except Exception as exc:
            failed_count += 1
            log.warning(
                "LLM fact-check evaluation failed",
                extra={"claim_index": idx, "error_type": type(exc).__name__},
            )
            continue

        parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else extract_json_from_text(resp.text)
        if not isinstance(parsed, dict) or not parsed.get("verdict"):
            failed_count += 1
            log.warning("Malformed JSON response from fact-check provider", extra={"claim_index": idx})
            continue

        verdict = str(parsed.get("verdict") or "").lower().strip()
        if verdict not in ("supported", "disputed", "unverifiable"):
            failed_count += 1
            log.warning("Invalid verdict value from fact-check provider", extra={"claim_index": idx})
            continue

        explanation = str(parsed.get("explanation") or "")
        success_count += 1
        results.append(
            {
                "claim": claim,
                "verdict": verdict,
                "explanation": explanation,
                "sources": [
                    {
                        "title": str(s.get("title") or ""),
                        "url": str(s.get("url") or ""),
                        "snippet": str(s.get("snippet") or "")[:300],
                    }
                    for s in sources[:4]
                ],
                "checked_at": utc_now_iso(),
            }
        )

    total_search_failures = search_unavailable_count + search_malformed_count
    total_failures = failed_count + total_search_failures
    total_suppressed = excluded_privacy_count + unusable_query_count
    has_transient_failures = total_failures > 0

    if success_count > 0 and (total_failures > 0 or total_suppressed > 0):
        status = "partially_checked"
    elif success_count == 0 and total_failures == 0:
        if excluded_privacy_count > 0:
            status = "skipped_privacy_restricted"
        else:
            status = "skipped_unusable_query"
    elif success_count == 0 and search_unavailable_count > 0 and failed_count == 0 and search_malformed_count == 0:
        status = "unavailable"
    elif success_count == 0 and total_failures > 0:
        status = "failed"
    else:
        status = "checked"

    log.info(
        "Fact-check pass complete",
        extra={
            "claims_succeeded": success_count,
            "claims_failed": failed_count,
            "claims_excluded_privacy": excluded_privacy_count,
            "claims_unusable_query": unusable_query_count,
            "search_unavailable": search_unavailable_count,
            "search_malformed": search_malformed_count,
            "status": status,
        },
    )
    return results, status, has_transient_failures


def run_fact_check_pass(
    router: ProviderRouter,
    post: dict[str, Any],
    claims: list[str],
    *,
    local_only_mode: bool = False,
    settings: Settings | None = None,
    restricted_evidence_texts: Sequence[str] = (),
    search_fn: Callable[[str], Any] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    results, status, _has_failures = evaluate_fact_check_pass(
        router,
        post,
        claims,
        local_only_mode=local_only_mode,
        settings=settings,
        restricted_evidence_texts=restricted_evidence_texts,
        search_fn=search_fn,
    )
    return results, status
