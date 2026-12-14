"""Separate fact-check pass for posts with checkable factual claims."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from app.db import utc_now_iso
from app.logging_setup import get_stage_logger
from app.providers.base import extract_json_from_text
from app.providers.router import ProviderRouter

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


def search_web_ddgs(query: str, max_results: int = 4) -> list[dict[str, str]]:
    """Free web search using DuckDuckGo (ddgs)."""
    try:
        from ddgs import DDGS  # type: ignore

        results: list[dict[str, str]] = []
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append(
                    {
                        "title": str(item.get("title") or ""),
                        "url": str(item.get("href") or item.get("url") or ""),
                        "snippet": str(item.get("body") or item.get("snippet") or ""),
                    }
                )
        return [r for r in results if r["url"]]
    except Exception:
        return []


def run_fact_check_pass(
    router: ProviderRouter,
    post: dict[str, Any],
    claims: list[str],
    *,
    local_only_mode: bool = False,
    search_fn: Callable[[str], list[dict[str, str]]] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """
    Fact-checks extracted factual claims in a separate pass.
    - Ignores pure opinions.
    - NEVER includes user_note or user_reason so personal notes never override fact-checking.
    - Skips outbound web search when local_only_mode=True.
    """
    post_id = post.get("id")
    log = get_stage_logger("factcheck", post_id=post_id)

    checkable = [c.strip() for c in claims if c and not is_opinion_not_claim(c)]
    if not checkable:
        return [], "not_applicable"

    if local_only_mode and search_fn is None:
        log.info("LOCAL_ONLY_MODE enabled; skipping external fact-check web search")
        return [], "skipped_local_only"

    searcher = search_fn or search_web_ddgs
    results: list[dict[str, Any]] = []
    had_error = False

    for claim in checkable[:5]:
        try:
            sources = searcher(claim)
        except Exception as exc:
            log.warning("Web search failed for claim", extra={"claim": claim, "error": str(exc)})
            sources = []

        if not sources:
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

        sources_text = "\n".join(
            f"- [{s.get('title', 'Source')}]({s.get('url', '')}): {s.get('snippet', '')}"
            for s in sources[:4]
        )
        # Deliberately excludes user_note and user_reason
        prompt = (
            f"Evaluate claim against the retrieved web search sources.\n"
            f"Claim: {claim}\n\n"
            f"Retrieved sources:\n{sources_text}\n\n"
            f'Return STRICT JSON: {{"verdict": "supported" | "disputed" | "unverifiable", "explanation": "brief reason citing sources"}}'
        )
        system_prompt = (
            "You are a neutral fact-check assistant, not a judge. Base your verdict strictly on the provided sources. "
            "If sources are inconclusive or conflict without clear proof, return 'unverifiable'."
        )

        try:
            resp = router.generate(
                prompt,
                post_id=post_id,
                operation="factcheck_evaluation",
                system_prompt=system_prompt,
                expect_json=True,
                temperature=0.0,
            )
            parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else extract_json_from_text(resp.text)
            verdict = str((parsed or {}).get("verdict") or "unverifiable").lower().strip()
            if verdict not in ("supported", "disputed", "unverifiable"):
                verdict = "unverifiable"
            explanation = str((parsed or {}).get("explanation") or "")
        except Exception as exc:
            had_error = True
            log.warning("LLM fact-check evaluation failed", extra={"claim": claim, "error": str(exc)})
            verdict = "unverifiable"
            explanation = f"Fact-check evaluation failed: {exc}"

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

    status = "error" if had_error and not results else "checked"
    log.info("Fact-check pass complete", extra={"claims_checked": len(results), "status": status})
    return results, status
