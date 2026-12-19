"""Collection suggestion: always prefers existing collections first; proposes new only if nothing fits."""

from __future__ import annotations

import re
from typing import Any

from app.pipeline.reconcile import ReconciledAnalysis


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def choose_collection(
    *,
    post: dict[str, Any],
    reconciled: ReconciledAnalysis,
    existing_collections: list[str],
    similar_posts: list[dict[str, Any]] | None = None,
) -> tuple[str | None, bool]:
    """
    Returns (collection_name, is_new_proposal).
    Strictly prefers existing collections before proposing a new one.
    """
    if not existing_collections:
        if reconciled.suggested_collection:
            return reconciled.suggested_collection.strip(), True
        fallback = (reconciled.content_type or "General").title()
        return fallback, True

    existing_by_lower = {c.strip().lower(): c.strip() for c in existing_collections if c.strip()}
    generic_buckets = {"general", "other", "misc", "unsorted", "uncategorized"}

    # 0. Local deterministic personalization priority:
    # Because private user notes, reasons, and tags are withheld from cloud prompts by default,
    # apply explicit local user annotations and similar-post votes first when they identify a
    # specific existing collection (especially if the cloud model fell back to a generic bucket).
    local_user_tokens = _tokens(
        " ".join(
            [
                post.get("user_note") or "",
                post.get("user_reason") or "",
                " ".join(post.get("user_tags") or []),
            ]
        )
    )
    if local_user_tokens:
        best_local_score = 0
        best_local_col: str | None = None
        for low, canonical in existing_by_lower.items():
            if low in generic_buckets:
                continue
            overlap = len(local_user_tokens & _tokens(low))
            if overlap > best_local_score:
                best_local_score = overlap
                best_local_col = canonical
        if best_local_col and best_local_score >= 1:
            return best_local_col, False

    # 1. Exact match with LLM's specific (non-generic) suggestion
    if reconciled.suggested_collection:
        key = reconciled.suggested_collection.strip().lower()
        if key in existing_by_lower and key not in generic_buckets:
            return existing_by_lower[key], False

    # 2. Majority vote from similar past posts' final_collection if in existing_collections
    if similar_posts:
        votes: dict[str, int] = {}
        for sp in similar_posts:
            fc = (sp.get("final_collection") or sp.get("suggested_collection") or "").strip().lower()
            if fc in existing_by_lower and fc not in generic_buckets:
                votes[fc] = votes.get(fc, 0) + 1
        if votes:
            best_key = max(votes.items(), key=lambda item: item[1])[0]
            return existing_by_lower[best_key], False

    # 3. Token overlap between post tags/content_type/summary + LOCAL user annotations and existing collection names.
    # Deterministic local personalization happens strictly on-device without sending private notes to external LLMs.
    post_text = " ".join(
        [
            reconciled.content_type or "",
            " ".join(reconciled.tags or []),
            reconciled.about or "",
            post.get("caption") or "",
            post.get("user_note") or "",
            post.get("user_reason") or "",
            " ".join(post.get("user_tags") or []),
        ]
    )
    post_toks = _tokens(post_text)
    best_score = 0
    best_existing: str | None = None
    for low, canonical in existing_by_lower.items():
        col_toks = _tokens(low)
        overlap = len(post_toks & col_toks)
        if overlap > best_score:
            best_score = overlap
            best_existing = canonical

    if best_existing and best_score >= 1:
        return best_existing, False

    # 3b. If LLM explicitly suggested a generic existing collection ("General", etc.), use it cleanly
    if reconciled.suggested_collection:
        key = reconciled.suggested_collection.strip().lower()
        if key in existing_by_lower:
            return existing_by_lower[key], False

    # 4. Only propose a new collection when nothing existing fits
    if reconciled.suggested_collection and reconciled.suggested_collection.strip():
        return reconciled.suggested_collection.strip(), True

    return existing_collections[0], False
