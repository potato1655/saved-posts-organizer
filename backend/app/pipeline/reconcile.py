"""Visual description & final LLM reconciliation step."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from app.config import Settings
from app.logging_setup import get_stage_logger
from app.privacy import (
    OutboundPrivacyPolicy,
    build_similar_post_dependencies,
    ensure_outbound_dispatch_authorized,
    prepare_reconciliation_inputs,
    resolve_outbound_privacy_policy,
)
from app.providers.base import extract_json_from_text
from app.providers.router import ProviderRouter


@dataclass
class ReconciledAnalysis:
    about: str
    content_type: str
    summary: str
    tags: list[str] = field(default_factory=list)
    claims: list[str] = field(default_factory=list)
    why_saved: str = ""
    suggested_collection: str | None = None
    propose_new_collection: bool = False
    confidence: float = 0.0
    signals_mismatch: bool = False
    signals_mismatch_reason: str | None = None
    raw_json: dict[str, Any] = field(default_factory=dict)
    similar_post_dependencies: list[dict[str, Any]] = field(default_factory=list)


def describe_visuals(
    router: ProviderRouter,
    image_paths: list[Path],
    *,
    post_id: str,
    media_type: str,
    expected_privacy_revision: int | None = None,
    expected_evidence_revision: int | None = None,
    job_lease: Any = None,
) -> list[str]:
    """Describes images, carousel slides, or sampled video frames with the vision model."""
    log = get_stage_logger("vision", post_id=post_id)
    if not image_paths:
        return []

    descriptions: list[str] = []
    # Batch up to 4 frames/slides per call to keep Gemini free-tier requests economical
    batch_size = 4
    require_strict = bool(
        expected_privacy_revision is not None or expected_evidence_revision is not None or job_lease is not None
    )
    for i in range(0, len(image_paths), batch_size):
        ensure_outbound_dispatch_authorized(
            router.db,
            router.settings,
            post_id=post_id,
            expected_privacy_revision=expected_privacy_revision,
            expected_evidence_revision=expected_evidence_revision,
            job_lease=job_lease,
            operation="vision_description",
            require_post_record=require_strict,
        )
        batch = image_paths[i : i + batch_size]
        label = "carousel slides" if media_type == "carousel" else "video frames" if media_type in ("video", "reel") else "image"
        prompt = (
            f"Describe what is visually happening in these {len(batch)} {label} (in order). "
            "Include objects, people, actions, visual tone (satire/meme/news clip/tutorial), and any visible context. "
            "Be concise and factual."
        )
        resp = router.generate(
            prompt,
            post_id=post_id,
            operation="vision_description",
            image_paths=batch,
            expect_json=False,
            expected_privacy_revision=expected_privacy_revision,
            expected_evidence_revision=expected_evidence_revision,
            job_lease=job_lease,
            require_post_record=require_strict,
        )
        if resp.text.strip():
            descriptions.append(resp.text.strip())
    log.info("Vision description complete", extra={"images_count": len(image_paths), "batches": len(descriptions)})
    return descriptions


def build_reconciliation_prompt(
    post: dict[str, Any],
    *,
    ocr_text: str,
    transcript: str,
    audio_classification: str,
    visual_descriptions: list[str],
    existing_collections: list[str],
    similar_posts: list[dict[str, Any]] | None = None,
    privacy_policy: OutboundPrivacyPolicy | None = None,
    settings: Settings | None = None,
) -> str:
    policy = privacy_policy or resolve_outbound_privacy_policy(settings)
    sanitized = prepare_reconciliation_inputs(
        post,
        ocr_text=ocr_text,
        transcript=transcript,
        audio_classification=audio_classification,
        visual_descriptions=visual_descriptions,
        existing_collections=existing_collections,
        similar_posts=similar_posts,
        policy=policy,
        settings=settings,
    )

    comment_lines = sanitized["comments"]

    similar_section = "None yet."
    if sanitized["similar_posts"]:
        sim_lines = []
        for sp in sanitized["similar_posts"]:
            line = (
                f"- Past post ({sp.get('content_type', 'unknown')}): summary={sp.get('summary', '')} | "
                f"collection={sp.get('collection') or 'none'}"
            )
            if policy.share_personal_annotations and (sp.get("user_reason") or sp.get("user_note")):
                line += f" | user_reason={sp.get('user_reason', '')} | user_note={sp.get('user_note', '')}"
            sim_lines.append(line)
        similar_section = "\n".join(sim_lines)

    audio_note = (
        "BACKGROUND MUSIC (trending song — DO NOT treat song lyrics as the post's content)"
        if audio_classification == "background_music"
        else f"{sanitized['audio_classification']} | transcript: {sanitized['transcript'] or '(none)'}"
    )

    user_context = ""
    if policy.share_personal_annotations and (
        sanitized.get("user_note") or sanitized.get("user_reason") or sanitized.get("user_tags")
    ):
        user_context = (
            f"\nUser's own edits/notes (use as extra context for why saved & grouping, NOT for overriding facts):\n"
            f"- User reason: {sanitized.get('user_reason') or ''}\n"
            f"- User note: {sanitized.get('user_note') or ''}\n"
            f"- User tags: {', '.join(sanitized.get('user_tags') or [])}\n"
        )

    metadata_lines = [f"- Media type: {sanitized['media_type']}"]
    if policy.share_identifying_metadata:
        metadata_lines.insert(0, f"- URL: {sanitized.get('url') or '(omitted)'}")
        metadata_lines.insert(1, f"- Author: @{sanitized.get('author') or 'unknown'}")
        metadata_lines.append(f"- Posted at: {sanitized.get('posted_at') or 'unknown'}")
    metadata_lines.append(f"- Caption: {sanitized['caption'] or '(none)'}")
    metadata_lines.append(f"- Hashtags: {', '.join(sanitized['hashtags']) or '(none)'}")
    metadata_block = "\n".join(metadata_lines)

    cols_str = ", ".join(sanitized["existing_collections"]) if sanitized["existing_collections"] else "None"

    return f"""Analyze all signals from this saved social post and reconcile them into a single JSON object.

Post metadata:
{metadata_block}

Top comments (watch for warnings like "old footage", "fake", "satire"):
{chr(10).join(comment_lines) if comment_lines else '(none)'}

On-screen OCR text:
{sanitized['ocr_text'] or '(none)'}

Visual descriptions (frames/slides):
{chr(10).join(f'- {d}' for d in sanitized['visual_descriptions']) if sanitized['visual_descriptions'] else '(none)'}

Audio / Speech:
{audio_note}
{user_context}
Existing collections: {cols_str}

Similar past posts (anonymized category signals):
{similar_section}

Return STRICT JSON with exactly these keys:
{{
  "about": "what the post is actually about (1-2 sentences)",
  "content_type": "one of: news, opinion, meme, recipe, satire, tutorial, fitness, reference, entertainment, general",
  "summary": "concise 2-3 sentence summary",
  "tags": ["3-6 lowercase topic tags"],
  "claims": ["checkable factual claims made by the post; empty list [] if none or purely opinion/joke"],
  "why_saved": "likely reason a user saved this post",
  "suggested_collection": "pick from Existing collections if one fits; only propose a new collection name if nothing fits",
  "propose_new_collection": false,
  "confidence": 0.0 to 1.0,
  "signals_mismatch": true or false,
  "signals_mismatch_reason": "explanation if caption, visuals, speech, OCR, or comments disagree, else null"
}}
"""


def reconcile_post_signals(
    router: ProviderRouter,
    settings: Settings,
    post: dict[str, Any],
    *,
    ocr_text: str,
    transcript: str,
    audio_classification: str,
    visual_descriptions: list[str],
    existing_collections: list[str],
    similar_posts: list[dict[str, Any]] | None = None,
    privacy_policy: OutboundPrivacyPolicy | None = None,
    expected_privacy_revision: int | None = None,
    expected_evidence_revision: int | None = None,
    job_lease: Any = None,
) -> ReconciledAnalysis:
    post_id = post["id"]
    log = get_stage_logger("reconcile", post_id=post_id)
    policy = privacy_policy or resolve_outbound_privacy_policy(settings)
    require_strict = bool(
        expected_privacy_revision is not None or expected_evidence_revision is not None or job_lease is not None
    )

    # Revalidate live persisted privacy state for post & similar posts immediately before prompt build
    live_post = (router.db.get_post(post_id) if getattr(router, "db", None) is not None else None) or post
    live_similar: list[dict[str, Any]] = []
    for sp in similar_posts or []:
        sp_id = str(sp.get("id") or "").strip()
        resolved_sp = sp
        if sp_id and getattr(router, "db", None) is not None:
            fresh_sp = router.db.get_post(sp_id)
            if fresh_sp is not None:
                resolved_sp = fresh_sp
        live_similar.append(resolved_sp)

    included_similar_deps = build_similar_post_dependencies(live_similar, policy=policy)
    included_similar_ids = [d["post_id"] for d in included_similar_deps]

    ensure_outbound_dispatch_authorized(
        getattr(router, "db", None),
        settings,
        post_id=post_id,
        expected_privacy_revision=expected_privacy_revision,
        expected_evidence_revision=expected_evidence_revision,
        job_lease=job_lease,
        operation="reconciliation",
        similar_post_ids=included_similar_ids,
        similar_post_dependencies=included_similar_deps,
        require_post_record=require_strict,
    )

    prompt = build_reconciliation_prompt(
        live_post,
        ocr_text=ocr_text,
        transcript=transcript,
        audio_classification=audio_classification,
        visual_descriptions=visual_descriptions,
        existing_collections=existing_collections,
        similar_posts=live_similar,
        privacy_policy=policy,
        settings=settings,
    )
    system_prompt = (
        "You are an objective post-analysis assistant. Reconcile caption, comments, OCR, visuals, and speech. "
        "If confidence is low or signals are ambiguous, report low confidence (<0.55) instead of guessing. "
        "Always output valid JSON."
    )

    resp = router.generate(
        prompt,
        post_id=post_id,
        operation="reconciliation",
        system_prompt=system_prompt,
        expect_json=True,
        temperature=0.1,
        expected_privacy_revision=expected_privacy_revision,
        expected_evidence_revision=expected_evidence_revision,
        job_lease=job_lease,
        similar_post_ids=included_similar_ids,
        similar_post_dependencies=included_similar_deps,
        require_post_record=require_strict,
    )

    parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else extract_json_from_text(resp.text)
    if not isinstance(parsed, dict):
        log.warning("Reconciliation did not return valid JSON; marking low confidence")
        return ReconciledAnalysis(
            about="Could not parse structured reconciliation output.",
            content_type="general",
            summary=resp.text[:400] or "Analysis output unparseable.",
            tags=["needs-review"],
            claims=[],
            why_saved="Unclear — manual review needed.",
            suggested_collection=existing_collections[0] if existing_collections else None,
            propose_new_collection=False,
            confidence=0.25,
            signals_mismatch=False,
            signals_mismatch_reason=None,
            raw_json={"raw_text": resp.text},
            similar_post_dependencies=included_similar_deps,
        )

    confidence = float(parsed.get("confidence") or 0.0)
    confidence = max(0.0, min(1.0, confidence))
    tags = [str(t).strip().lower() for t in (parsed.get("tags") or []) if str(t).strip()]
    claims = [str(c).strip() for c in (parsed.get("claims") or []) if str(c).strip()]

    return ReconciledAnalysis(
        about=str(parsed.get("about") or ""),
        content_type=str(parsed.get("content_type") or "general"),
        summary=str(parsed.get("summary") or ""),
        tags=tags,
        claims=claims,
        why_saved=str(parsed.get("why_saved") or ""),
        suggested_collection=parsed.get("suggested_collection"),
        propose_new_collection=bool(parsed.get("propose_new_collection", False)),
        confidence=confidence,
        signals_mismatch=bool(parsed.get("signals_mismatch", False)),
        signals_mismatch_reason=parsed.get("signals_mismatch_reason"),
        raw_json=parsed,
        similar_post_dependencies=included_similar_deps,
    )
