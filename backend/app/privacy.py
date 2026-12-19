"""Centralized outbound privacy boundary for cloud AI analysis and external web searches."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

from app.config import Settings

CLOUD_PRIVACY_POLICY_VERSION = "2"

_URL_RE = re.compile(r"(?i)\b(?:https?|blob|data):[^\s<>\"')\]]+")
_EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_HANDLE_RE = re.compile(r"(?<![\w.])@[A-Za-z0-9_.]{2,32}\b")

_SENSITIVE_MEDIA_TAGS = frozenset({"sensitive", "personal-sensitive", "no-cloud-media"})
_PRIVATE_POST_TAGS = frozenset({"private", "private-post", "personal-only", "confidential", "do-not-upload"})

_SENSITIVE_MEDIA_FLAG_KEYS = ("sensitive_media", "private_media", "skip_cloud_media", "is_sensitive")
_PRIVATE_POST_FLAG_KEYS = ("is_private", "private", "private_post", "privacy")

_EXPLICIT_TRUE_STRINGS = frozenset({"true", "1", "yes", "on", "restricted", "private", "sensitive"})
_EXPLICIT_FALSE_STRINGS = frozenset({"false", "0", "no", "off", "public", "none", ""})

_USABLE_STOPWORDS = frozenset(
    {
        "check",
        "see",
        "read",
        "link",
        "source",
        "via",
        "from",
        "about",
        "this",
        "that",
        "the",
        "and",
        "for",
        "with",
        "post",
        "url",
        "http",
        "https",
    }
)


def _interpret_conservative_flag(value: Any, *, key: str) -> tuple[bool, bool]:
    """
    Interprets a privacy/sensitivity metadata field conservatively.
    Returns (is_restricted, is_ambiguous).
    Explicit False/None/'false'/'0'/'no'/'public'/'' -> (False, False).
    Explicit True/'true'/'1'/'yes'/'private'/'sensitive'/'restricted' -> (True, False).
    Any unexpected/ambiguous non-empty value -> (True, True).
    """
    if value is None or isinstance(value, bool):
        return bool(value), False
    if isinstance(value, (int, float)):
        return (value != 0), False
    if isinstance(value, str):
        low = value.strip().lower()
        if key == "privacy" and low == "public":
            return False, False
        if low in _EXPLICIT_FALSE_STRINGS:
            return False, False
        if low in _EXPLICIT_TRUE_STRINGS:
            return True, False
        return True, True
    # Lists, dicts, etc. are ambiguous -> treat conservatively as restricted.
    return True, True


@dataclass(frozen=True)
class OutboundPrivacyPolicy:
    """Global versioned policy governing outbound cloud LLM and web-search behavior."""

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


@dataclass(frozen=True)
class PostPrivacyClassification:
    """
    Effective privacy regime distinguishing the four security/privacy levels:
    1. local_only_mode: global LOCAL_ONLY_MODE=true (zero outbound HTTP/search/cloud LLM).
    2. cloud_media_upload_restricted: global CLOUD_ALLOW_MEDIA_UPLOAD=false (withholds media & media-derived evidence from external services).
    3. sensitive_media_restricted: post-level sensitive media / ambiguous sensitivity (withholds images/frames/audio/OCR/transcripts/visuals/search/similar-post leaks).
    4. private_post_restricted: post-level private content / #private / ambiguous privacy (withholds entire post from external cloud LLM & search; prefers local-only or honest needs_review state).
    """

    local_only_mode: bool = False
    cloud_media_upload_restricted: bool = False
    sensitive_media_restricted: bool = False
    private_post_restricted: bool = False
    ambiguous_classification: bool = False

    @property
    def derived_media_evidence_restricted(self) -> bool:
        return (
            self.cloud_media_upload_restricted
            or self.sensitive_media_restricted
            or self.private_post_restricted
        )

    @property
    def cloud_reconciliation_restricted(self) -> bool:
        return self.private_post_restricted

    def fingerprint(self) -> dict[str, Any]:
        return {
            "policy_version": CLOUD_PRIVACY_POLICY_VERSION,
            "local_only_mode": self.local_only_mode,
            "cloud_media_upload_restricted": self.cloud_media_upload_restricted,
            "sensitive_media_restricted": self.sensitive_media_restricted,
            "private_post_restricted": self.private_post_restricted,
            "ambiguous_classification": self.ambiguous_classification,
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


def resolve_target_is_external_cloud(settings: Settings | None) -> bool:
    """Returns True when the configured LLM target can send data to an external cloud provider."""
    if settings is None:
        return True
    if settings.local_only_mode:
        return False
    mode = (settings.llm_provider or "gemini").strip().lower()
    if mode in ("mock", "ollama"):
        return False
    if mode == "auto" and not settings.gemini_api_key.strip() and settings.ollama_fallback_enabled:
        return False
    return True


def classify_post_privacy(
    post: dict[str, Any] | None,
    *,
    settings: Settings | None = None,
    policy: OutboundPrivacyPolicy | None = None,
) -> PostPrivacyClassification:
    """
    Computes conservative post privacy classification across global settings,
    metadata flags, hashtags/user_tags, and prior privacy restriction markers.
    """
    pol = policy or resolve_outbound_privacy_policy(settings)
    local_only = bool(settings.local_only_mode) if settings is not None else False
    global_media_restricted = not pol.allow_media_upload

    sensitive_media = False
    private_post = False
    ambiguous = False

    if isinstance(post, dict):
        raw_cap = post.get("raw_captured") if isinstance(post.get("raw_captured"), dict) else {}
        nested_raw = raw_cap.get("raw_captured") if isinstance(raw_cap.get("raw_captured"), dict) else {}

        for cand in (post, raw_cap, nested_raw):
            for key in _SENSITIVE_MEDIA_FLAG_KEYS:
                if key in cand:
                    res, amb = _interpret_conservative_flag(cand.get(key), key=key)
                    sensitive_media = sensitive_media or res
                    ambiguous = ambiguous or amb
            for key in _PRIVATE_POST_FLAG_KEYS:
                if key in cand:
                    res, amb = _interpret_conservative_flag(cand.get(key), key=key)
                    private_post = private_post or res
                    ambiguous = ambiguous or amb

        for tag_key in ("user_tags", "hashtags"):
            for raw_tag in post.get(tag_key) or []:
                norm_tag = str(raw_tag or "").strip().lower().lstrip("#")
                if norm_tag in _PRIVATE_POST_TAGS:
                    private_post = True
                elif norm_tag in _SENSITIVE_MEDIA_TAGS:
                    sensitive_media = True

    return PostPrivacyClassification(
        local_only_mode=local_only,
        cloud_media_upload_restricted=(global_media_restricted or sensitive_media or private_post),
        sensitive_media_restricted=sensitive_media,
        private_post_restricted=private_post,
        ambiguous_classification=ambiguous,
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


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", (text or "").lower()) if len(t) >= 3 and t not in _USABLE_STOPWORDS}


def claim_matches_restricted_evidence(
    claim: str,
    restricted_sources: Sequence[str],
    *,
    caption_text: str = "",
) -> bool:
    """
    Returns True if a claim appears to originate from restricted derived media evidence
    (e.g. OCR text, transcripts, or restricted visual descriptions) rather than public caption text.
    """
    clean_claim = re.sub(r"\s+", " ", (claim or "").strip().lower())
    if not clean_claim:
        return False

    non_empty_sources = [re.sub(r"\s+", " ", str(s or "").strip().lower()) for s in restricted_sources if str(s or "").strip()]
    if not non_empty_sources:
        return False

    caption_norm = re.sub(r"\s+", " ", (caption_text or "").strip().lower())
    for src in non_empty_sources:
        if len(clean_claim) >= 8 and clean_claim in src and clean_claim not in caption_norm:
            return True

    claim_tokens = _content_tokens(clean_claim)
    if not claim_tokens:
        return False
    restricted_tokens: set[str] = set()
    for src in non_empty_sources:
        restricted_tokens |= _content_tokens(src)
    caption_tokens = _content_tokens(caption_norm)

    restricted_only_hits = (claim_tokens & restricted_tokens) - caption_tokens
    if not restricted_only_hits:
        return False
    if any(len(tok) >= 8 for tok in restricted_only_hits):
        return True
    overlap_ratio = len(claim_tokens & restricted_tokens) / max(1, len(claim_tokens))
    return overlap_ratio >= 0.5 or len(restricted_only_hits) >= 2


def sanitize_search_query_detailed(
    claim: str,
    post: dict[str, Any] | None = None,
    *,
    policy: OutboundPrivacyPolicy | None = None,
    restricted_evidence_texts: Sequence[str] = (),
    max_chars: int = 280,
) -> tuple[str, str | None]:
    """
    Builds a minimal external search query from a factual claim and explains exclusions cleanly.
    Returns (sanitized_query, skip_reason) where skip_reason is None, 'excluded_privacy',
    or 'empty_or_unusable_query'.
    """
    raw = str(claim or "").strip()
    if not raw:
        return "", "empty_or_unusable_query"

    pol = policy or OutboundPrivacyPolicy()
    post_priv = classify_post_privacy(post, policy=pol)
    if post_priv.private_post_restricted:
        return "", "excluded_privacy"

    if post_priv.derived_media_evidence_restricted:
        restricted_pool = list(restricted_evidence_texts or ())
        if isinstance(post, dict):
            restricted_pool.extend(
                [
                    str(post.get("ocr_text") or ""),
                    str(post.get("transcript") or ""),
                    *[str(v or "") for v in (post.get("visual_descriptions") or [])],
                ]
            )
        if claim_matches_restricted_evidence(
            raw,
            restricted_pool,
            caption_text=str(post.get("caption") or "") if isinstance(post, dict) else "",
        ):
            return "", "excluded_privacy"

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
    step1 = sanitize_outbound_text(raw, policy=search_policy, forbidden_fragments=frags, max_chars=max_chars)
    had_private_redaction = "[private-note-redacted]" in step1
    had_identifier_redaction = any(tok in step1 for tok in ("[url]", "[email]", "@user"))

    clean = (
        step1.replace("[url]", " ")
        .replace("[email]", " ")
        .replace("[private-note-redacted]", " ")
        .replace("@user", " ")
    )
    clean = re.sub(r"\s+", " ", clean).strip()
    clean_stripped = re.sub(r"^[\W_]+|[\W_]+$", "", clean)
    meaningful_words = [w for w in re.findall(r"[A-Za-z0-9_]+", clean_stripped) if w.lower() not in _USABLE_STOPWORDS]

    if not clean_stripped:
        if had_private_redaction:
            return "", "excluded_privacy"
        return "", "empty_or_unusable_query"

    if (had_private_redaction or had_identifier_redaction) and not meaningful_words:
        return "", "excluded_privacy" if had_private_redaction else "empty_or_unusable_query"

    if len(clean_stripped) < 4 and not meaningful_words:
        return "", "empty_or_unusable_query"

    return clean[:max_chars].strip(), None


def sanitize_search_query(
    claim: str,
    post: dict[str, Any] | None = None,
    *,
    policy: OutboundPrivacyPolicy | None = None,
    restricted_evidence_texts: Sequence[str] = (),
    max_chars: int = 280,
) -> str:
    """Backward-compatible wrapper returning the sanitized query string (or '' if excluded/unusable)."""
    query, _reason = sanitize_search_query_detailed(
        claim,
        post,
        policy=policy,
        restricted_evidence_texts=restricted_evidence_texts,
        max_chars=max_chars,
    )
    return query


def is_media_cloud_restricted(
    post: dict[str, Any],
    *,
    settings: Settings | None = None,
    policy: OutboundPrivacyPolicy | None = None,
) -> bool:
    """
    Returns True when media AND media-derived evidence (images, frames, audio, OCR,
    transcripts, visual descriptions) must be withheld from external cloud services.
    """
    classification = classify_post_privacy(post, settings=settings, policy=policy)
    if settings is not None and not resolve_target_is_external_cloud(settings):
        # Local mock/ollama or local_only_mode never sends media bytes off-device; however,
        # explicit post-level flags & CLOUD_ALLOW_MEDIA_UPLOAD=false still govern derived outbound filtering.
        if settings.llm_provider.strip().lower() in ("mock", "ollama") and not classification.sensitive_media_restricted and not classification.private_post_restricted:
            return False
    return classification.derived_media_evidence_restricted


def _is_similar_post_restricted_for_cloud(
    sp: dict[str, Any],
    *,
    policy: OutboundPrivacyPolicy,
) -> bool:
    sp_class = classify_post_privacy(sp, policy=OutboundPrivacyPolicy(allow_media_upload=True))
    if sp_class.private_post_restricted or sp_class.sensitive_media_restricted or sp_class.ambiguous_classification:
        return True
    sp_unavail = set(sp.get("unavailable_layers") or [])
    if sp_unavail & {"cloud_privacy_restricted", "reconciliation_privacy_restricted", "visual_privacy_restricted", "factcheck_privacy_restricted"}:
        return True
    if not policy.allow_media_upload:
        # When global cloud media upload is disabled, do not export summaries from past posts that were derived from media.
        if sp.get("visual_descriptions") or sp.get("ocr_text") or sp.get("transcript"):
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
    settings: Settings | None = None,
) -> dict[str, Any]:
    """
    Builds the privacy-filtered payload used for outbound reconciliation prompt construction and input fingerprinting.
    - Excludes private notes/reasons/tags, post URLs, usernames, signed media URLs, and excess comments by default.
    - Withholds OCR text, transcripts, audio metadata, and visual descriptions whenever media or the post is privacy-restricted.
    - Excludes similar posts that are private, media-sensitive, or contain derived restricted evidence.
    """
    pol = policy or resolve_outbound_privacy_policy(settings)
    post_priv = classify_post_privacy(post, settings=settings, policy=pol)
    frags = collect_private_annotation_fragments(post)

    # Explicitly private posts must never export content to outbound reconciliation payloads.
    if post_priv.private_post_restricted:
        return {
            "privacy_restricted": True,
            "media_type": str(post.get("media_type") or "unknown"),
            "caption": "",
            "hashtags": [],
            "comments": [],
            "ocr_text": "",
            "transcript": "",
            "audio_classification": "withheld_privacy_policy",
            "visual_descriptions": [],
            "existing_collections": [],
            "similar_posts": [],
        }

    withhold_media_derived = post_priv.derived_media_evidence_restricted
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
        if _is_similar_post_restricted_for_cloud(sp, policy=pol):
            continue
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
        "privacy_restricted": False,
        "media_derived_withheld": withhold_media_derived,
        "media_type": str(post.get("media_type") or "unknown"),
        "caption": sanitize_outbound_text(post.get("caption"), policy=pol, forbidden_fragments=frags, max_chars=2500),
        "hashtags": [
            sanitize_outbound_text(str(h).lstrip("#"), policy=pol, forbidden_fragments=frags, max_chars=60)
            for h in (post.get("hashtags") or [])[:25]
            if str(h or "").strip()
        ],
        "comments": sanitized_comments,
        "ocr_text": "" if withhold_media_derived else sanitize_outbound_text(ocr_text, policy=pol, forbidden_fragments=frags, max_chars=2500),
        "transcript": "" if withhold_media_derived else sanitize_outbound_text(transcript, policy=pol, forbidden_fragments=frags, max_chars=2500),
        "audio_classification": "withheld_privacy_policy" if withhold_media_derived else str(audio_classification or "none"),
        "visual_descriptions": []
        if withhold_media_derived
        else [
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
