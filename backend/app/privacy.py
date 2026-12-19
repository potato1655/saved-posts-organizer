"""Centralized outbound privacy boundary for cloud AI analysis and external web searches."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

from app.config import Settings

CLOUD_PRIVACY_POLICY_VERSION = "1"

_URL_RE = re.compile(r"(?i)\b(?:https?|blob|data):[^\s<>\"')\]]+")
_EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_HANDLE_RE = re.compile(r"(?<![\w.])@[A-Za-z0-9_.]{2,32}\b")
_SENSITIVE_MARKERS = frozenset({"private", "sensitive", "personal-sensitive", "no-cloud-media"})


@dataclass(frozen=True)
class OutboundPrivacyPolicy:
    """Versioned policy controlling what fields may leave the device for external LLM/search calls."""

    policy_version: str = CLOUD_PRIVACY_POLICY_VERSION
    share_personal_annotations: bool = False
    share_identifying_metadata: bool = False
    redact_inline_identifiers: bool = True
    max_comments: int = 3
    max_comment_chars: int = 200
    allow_media_upload: bool = True

    def fingerprint(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "share_personal_annotations": self.share_personal_annotations,
            "share_identifying_metadata": self.share_identifying_metadata,
            "redact_inline_identifiers": self.redact_inline_identifiers,
            "max_comments": self.max_comments,
            "max_comment_chars": self.max_comment_chars,
            "allow_media_upload": self.allow_media_upload,
        }


def resolve_outbound_privacy_policy(settings: Settings | None = None) -> OutboundPrivacyPolicy:
    """Resolves the active outbound privacy policy (fail-closed defaults if settings absent)."""
    if settings is None:
        return OutboundPrivacyPolicy()
    return OutboundPrivacyPolicy(
        policy_version=CLOUD_PRIVACY_POLICY_VERSION,
        share_personal_annotations=bool(settings.cloud_share_personal_annotations),
        share_identifying_metadata=bool(settings.cloud_share_identifying_metadata),
        redact_inline_identifiers=bool(settings.cloud_redact_inline_identifiers),
        max_comments=max(0, min(10, int(settings.cloud_max_comments))),
        max_comment_chars=max(40, min(1000, int(settings.cloud_max_comment_chars))),
        allow_media_upload=bool(settings.cloud_allow_media_upload),
    )


def collect_private_annotation_fragments(post: dict[str, Any] | None) -> tuple[str, ...]:
    """Collects non-trivial private note/reason strings (>=8 chars) so accidental echoes are scrubbed."""
    if not isinstance(post, dict):
        return ()
    fragments: list[str] = []
    for key in ("user_note", "user_reason"):
        val = str(post.get(key) or "").strip()
        if len(val) >= 8:
            fragments.append(val)
    # Remove longer matches first to prevent partial replacement leaks.
    return tuple(sorted(set(fragments), key=len, reverse=True))


def sanitize_outbound_text(
    text: Any,
    *,
    policy: OutboundPrivacyPolicy | None = None,
    forbidden_fragments: Sequence[str] = (),
    max_chars: int | None = None,
) -> str:
    """Sanitizes text before outbound cloud prompts or external searches."""
    pol = policy or OutboundPrivacyPolicy()
    clean = str(text or "").strip()
    if not clean:
        return ""

    if not pol.share_personal_annotations:
        for frag in forbidden_fragments:
            f = str(frag or "").strip()
            if len(f) >= 8 and f.lower() in clean.lower():
                clean = re.sub(re.escape(f), "[private-note-redacted]", clean, flags=re.IGNORECASE)

    if pol.redact_inline_identifiers and not pol.share_identifying_metadata:
        clean = _URL_RE.sub("[url]", clean)
        clean = _EMAIL_RE.sub("[email]", clean)
        clean = _HANDLE_RE.sub("@user", clean)

    clean = re.sub(r"[ \t]+", " ", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    if max_chars is not None and max_chars > 0 and len(clean) > max_chars:
        clean = clean[: max(1, max_chars - 3)].rstrip() + "..."
    return clean


def sanitize_search_query(
    claim: str,
    post: dict[str, Any] | None = None,
    *,
    policy: OutboundPrivacyPolicy | None = None,
    max_chars: int = 280,
) -> str:
    """Builds a minimal external search query from a factual claim, excluding private annotations and handles."""
    pol = policy or OutboundPrivacyPolicy()
    # Force-redact private annotations even if share_personal_annotations were opted in elsewhere;
    # personal notes must NEVER influence or leak into web search queries.
    search_policy = OutboundPrivacyPolicy(
        policy_version=pol.policy_version,
        share_personal_annotations=False,
        share_identifying_metadata=False,
        redact_inline_identifiers=True,
        max_comments=pol.max_comments,
        max_comment_chars=pol.max_comment_chars,
        allow_media_upload=pol.allow_media_upload,
    )
    frags = collect_private_annotation_fragments(post)
    clean = sanitize_outbound_text(claim, policy=search_policy, forbidden_fragments=frags, max_chars=max_chars)
    clean = clean.replace("[url]", " ").replace("[email]", " ").replace("[private-note-redacted]", " ").replace("@user", " ")
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean[:max_chars].strip()


def is_media_cloud_restricted(
    post: dict[str, Any],
    *,
    settings: Settings | None = None,
    policy: OutboundPrivacyPolicy | None = None,
) -> bool:
    """
    Determines whether visual media bytes should be withheld from external cloud uploads.
    Triggered by explicit settings (`cloud_allow_media_upload=False`) or post-level
    personal/sensitive flags (`raw_captured.sensitive_media`, `skip_cloud_media`, or `#private` tags).
    """
    pol = policy or resolve_outbound_privacy_policy(settings)
    target_provider = (settings.llm_provider.lower().strip() if settings is not None else "gemini")
    # Local offline / mock runs do not transmit media off-device.
    if target_provider in ("mock", "ollama") or (settings is not None and settings.local_only_mode):
        return False
    if not pol.allow_media_upload:
        return True

    raw_cap = post.get("raw_captured") if isinstance(post.get("raw_captured"), dict) else {}
    nested_raw = raw_cap.get("raw_captured") if isinstance(raw_cap.get("raw_captured"), dict) else {}
    for candidate_map in (raw_cap, nested_raw):
        for flag_key in ("sensitive_media", "private_media", "skip_cloud_media", "is_sensitive"):
            val = candidate_map.get(flag_key)
            if isinstance(val, bool) and val:
                return True
            if isinstance(val, str) and val.strip().lower() in ("true", "1", "yes"):
                return True

    for tag_list_key in ("user_tags", "hashtags"):
        for tag in post.get(tag_list_key) or []:
            if str(tag or "").strip().lower().lstrip("#") in _SENSITIVE_MARKERS:
                return True
    return False


def prepare_reconciliation_inputs(
    post: dict[str, Any],
    *,
    ocr_text: str,
    transcript: str,
    audio_classification: str,
    visual_descriptions: Sequence[str],
    existing_collections: Sequence[str],
    similar_posts: Sequence[dict[str, Any]] | None = None,
    policy: OutboundPrivacyPolicy | None = None,
) -> dict[str, Any]:
    """
    Builds the privacy-filtered payload used for reconciliation prompt construction and input fingerprinting.
    By default excludes private notes/reasons/tags, similar-post private annotations, post URLs,
    usernames, signed media URLs, and excess comments.
    """
    pol = policy or OutboundPrivacyPolicy()
    frags = collect_private_annotation_fragments(post)

    raw_comments = post.get("top_comments") or []
    sanitized_comments: list[str] = []
    for c in list(raw_comments)[: pol.max_comments]:
        if isinstance(c, dict):
            c_text = sanitize_outbound_text(
                c.get("text", ""),
                policy=pol,
                forbidden_fragments=frags,
                max_chars=pol.max_comment_chars,
            )
            if not c_text:
                continue
            if pol.share_identifying_metadata:
                c_author = sanitize_outbound_text(c.get("author") or "user", policy=pol, max_chars=40)
                sanitized_comments.append(f"- @{c_author}: {c_text}")
            else:
                sanitized_comments.append(f"- {c_text}")
        else:
            c_text = sanitize_outbound_text(c, policy=pol, forbidden_fragments=frags, max_chars=pol.max_comment_chars)
            if c_text:
                sanitized_comments.append(f"- {c_text}")

    sanitized_similar: list[dict[str, Any]] = []
    for sp in similar_posts or []:
        sp_frags = frags + collect_private_annotation_fragments(sp)
        entry: dict[str, Any] = {
            "content_type": str(sp.get("content_type") or "unknown")[:40],
            "summary": sanitize_outbound_text(
                sp.get("ai_summary") or sp.get("about") or "",
                policy=pol,
                forbidden_fragments=sp_frags,
                max_chars=180,
            ),
            "collection": sanitize_outbound_text(
                sp.get("final_collection") or sp.get("suggested_collection") or "",
                policy=pol,
                forbidden_fragments=(),
                max_chars=80,
            ),
        }
        if pol.share_personal_annotations:
            entry["user_reason"] = str(sp.get("user_reason") or sp.get("why_saved") or "")[:180]
            entry["user_note"] = str(sp.get("user_note") or "")[:180]
        sanitized_similar.append(entry)

    payload: dict[str, Any] = {
        "media_type": str(post.get("media_type") or "unknown"),
        "caption": sanitize_outbound_text(post.get("caption"), policy=pol, forbidden_fragments=frags, max_chars=2500),
        "hashtags": [
            sanitize_outbound_text(str(h).lstrip("#"), policy=pol, forbidden_fragments=frags, max_chars=60)
            for h in (post.get("hashtags") or [])[:25]
            if str(h or "").strip()
        ],
        "comments": sanitized_comments,
        "ocr_text": sanitize_outbound_text(ocr_text, policy=pol, forbidden_fragments=frags, max_chars=2500),
        "transcript": sanitize_outbound_text(transcript, policy=pol, forbidden_fragments=frags, max_chars=2500),
        "audio_classification": str(audio_classification or "none"),
        "visual_descriptions": [
            sanitize_outbound_text(v, policy=pol, forbidden_fragments=frags, max_chars=1000)
            for v in (visual_descriptions or [])
            if str(v or "").strip()
        ],
        "existing_collections": [
            sanitize_outbound_text(c, policy=pol, max_chars=80)
            for c in (existing_collections or [])
            if str(c or "").strip()
        ],
        "similar_posts": sanitized_similar,
    }

    if pol.share_identifying_metadata:
        payload["url"] = str(post.get("url") or "")
        payload["author"] = str(post.get("author") or "")
        payload["posted_at"] = str(post.get("posted_at") or "")

    if pol.share_personal_annotations:
        payload["user_reason"] = str(post.get("user_reason") or "")
        payload["user_note"] = str(post.get("user_note") or "")
        payload["user_tags"] = [str(t) for t in (post.get("user_tags") or []) if str(t or "").strip()]

    return payload
