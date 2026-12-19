"""Centralized outbound privacy boundary, durable privacy merge helpers, and pre-dispatch guards."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

from app.config import Settings
from app.providers.base import ProviderError

CLOUD_PRIVACY_POLICY_VERSION = "2"

_URL_RE = re.compile(r"(?i)\b(?:https?|blob|data):[^\s<>\"')\]]+")
_EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_HANDLE_RE = re.compile(r"(?<![\w.])@[A-Za-z0-9_.]{2,32}\b")

_SENSITIVE_MEDIA_TAGS = frozenset(
    {"sensitive", "sensitive-media", "personal-sensitive", "no-cloud-media", "private-media"}
)
_PRIVATE_POST_TAGS = frozenset(
    {"private", "private-post", "personal-only", "confidential", "do-not-upload", "is-private"}
)

_SENSITIVE_MEDIA_FLAG_KEYS = ("sensitive_media", "private_media", "skip_cloud_media", "is_sensitive")
_PRIVATE_POST_FLAG_KEYS = ("is_private", "private", "private_post", "privacy")
ALL_PRIVACY_METADATA_KEYS = frozenset((*_SENSITIVE_MEDIA_FLAG_KEYS, *_PRIVATE_POST_FLAG_KEYS))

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


def normalize_privacy_tag(raw_tag: Any) -> str:
    """Canonical tag normalization matching hashtags, user tags, and underscores/spaces."""
    return str(raw_tag or "").strip().lower().lstrip("#").replace("_", "-").replace(" ", "-")


def extract_tag_privacy_flags(tags: Sequence[Any] | None) -> tuple[bool, bool]:
    """Returns (has_private_tag, has_sensitive_tag) across a tag collection."""
    has_priv = False
    has_sens = False
    for raw_tag in tags or ():
        norm_tag = normalize_privacy_tag(raw_tag)
        if not norm_tag:
            continue
        if norm_tag in _PRIVATE_POST_TAGS:
            has_priv = True
        elif norm_tag in _SENSITIVE_MEDIA_TAGS:
            has_sens = True
    return has_priv, has_sens


class PrivacyRevokedMidRunError(ProviderError):
    """
    Raised immediately when live persisted privacy state changes or blocks an
    outbound dispatch or stale checkpoint/publication attempt.
    """

    def __init__(
        self,
        message: str,
        *,
        post_id: str | None = None,
        operation: str = "outbound_dispatch",
        reason: str = "privacy_revoked",
    ) -> None:
        super().__init__(
            message,
            status_code=409,
            error_category="privacy_revoked",
            requires_manual_action=False,
        )
        self.post_id = post_id
        self.operation = operation
        self.reason = reason


class DependencyPrivacyRevokedError(PrivacyRevokedMidRunError):
    """
    Raised when a tracked related-post dependency becomes restricted, missing,
    or changes privacy/evidence revision mid-run or prior to checkpoint reuse.
    """

    def __init__(
        self,
        message: str,
        *,
        post_id: str | None = None,
        dependency_post_id: str | None = None,
        operation: str = "outbound_dispatch",
        reason: str = "similar_post_restricted",
    ) -> None:
        super().__init__(message, post_id=post_id, operation=operation, reason=reason)
        self.dependency_post_id = dependency_post_id


class StaleEvidenceMidRunError(ProviderError):
    """
    Raised when a post's material evidence revision changes mid-run or a required
    record is missing prior to outbound dispatch or fallback.
    """

    def __init__(
        self,
        message: str,
        *,
        post_id: str | None = None,
        operation: str = "outbound_dispatch",
        reason: str = "evidence_revision_changed",
    ) -> None:
        super().__init__(
            message,
            status_code=409,
            error_category="stale_evidence",
            requires_manual_action=False,
        )
        self.post_id = post_id
        self.operation = operation
        self.reason = reason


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
    2. cloud_media_upload_restricted: global CLOUD_ALLOW_MEDIA_UPLOAD=false.
    3. sensitive_media_restricted: post-level sensitive media / ambiguous sensitivity.
    4. private_post_restricted: post-level private content / #private / ambiguous privacy.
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


def _extract_flags_from_mapping(cand: dict[str, Any] | None) -> tuple[bool, bool, bool]:
    """Returns (private_post, sensitive_media, ambiguous) from one dict."""
    if not isinstance(cand, dict):
        return False, False, False
    priv = False
    sens = False
    amb = False
    for key in _SENSITIVE_MEDIA_FLAG_KEYS:
        if key in cand:
            res, is_amb = _interpret_conservative_flag(cand.get(key), key=key)
            sens = sens or res
            amb = amb or is_amb
    for key in _PRIVATE_POST_FLAG_KEYS:
        if key in cand:
            res, is_amb = _interpret_conservative_flag(cand.get(key), key=key)
            priv = priv or res
            amb = amb or is_amb
    return priv, sens, amb


def merge_capture_privacy_and_raw_captured(
    old_raw_outer: dict[str, Any] | None,
    new_nested_raw: dict[str, Any] | None,
    *,
    existing_is_private: bool = False,
    existing_sensitive_media: bool = False,
    existing_privacy_source: str = "default",
    merged_hashtags: Sequence[str] = (),
    existing_user_tags: Sequence[str] = (),
) -> tuple[dict[str, Any], bool, bool, str]:
    """
    Monotonically merges nested `raw_captured` metadata during untrusted POST /posts/capture recaptures.
    - Non-privacy fields (e.g. likes/metrics) update cleanly without erasing prior privacy flags.
    - Missing, partial, engagement-only, or explicit false privacy flags in untrusted recaptures
      NEVER weaken existing privacy restrictions.
    - Ambiguous or conflicting privacy signals resolve conservatively as restricted.
    Returns (merged_nested_raw, is_private, sensitive_media, privacy_source).
    """
    old_outer = old_raw_outer if isinstance(old_raw_outer, dict) else {}
    old_nested = old_outer.get("raw_captured") if isinstance(old_outer.get("raw_captured"), dict) else {}
    inc_nested = new_nested_raw if isinstance(new_nested_raw, dict) else {}

    merged_nested: dict[str, Any] = dict(old_nested)
    for k, v in inc_nested.items():
        if k in ALL_PRIVACY_METADATA_KEYS:
            continue
        if v is not None:
            merged_nested[k] = v

    old_priv_flag, old_sens_flag, old_amb = _extract_flags_from_mapping(old_nested)
    top_priv_flag, top_sens_flag, top_amb = _extract_flags_from_mapping(old_outer)
    new_priv_flag, new_sens_flag, new_amb = _extract_flags_from_mapping(inc_nested)

    tag_priv, tag_sens = extract_tag_privacy_flags([*merged_hashtags, *existing_user_tags])

    final_priv = bool(existing_is_private or old_priv_flag or top_priv_flag or new_priv_flag or tag_priv)
    final_sens = bool(existing_sensitive_media or old_sens_flag or top_sens_flag or new_sens_flag or tag_sens)

    # Preserve or escalate conservative canonical flags inside merged nested raw_captured
    if final_priv:
        merged_nested["is_private"] = True
        if "privacy" in merged_nested:
            merged_nested["privacy"] = "private"
    elif "privacy" in inc_nested and inc_nested.get("privacy") is not None:
        merged_nested["privacy"] = inc_nested.get("privacy")

    if final_sens:
        merged_nested["sensitive_media"] = True

    if (new_priv_flag or new_sens_flag or new_amb or tag_priv or tag_sens) and existing_privacy_source != "user_explicit":
        final_source = "capture"
    elif (final_priv or final_sens) and existing_privacy_source == "default":
        final_source = "capture"
    elif (new_priv_flag and not existing_is_private) or (new_sens_flag and not existing_sensitive_media):
        final_source = "capture"
    else:
        final_source = existing_privacy_source or "default"

    return merged_nested, final_priv, final_sens, final_source


def strip_privacy_flags_for_explicit_relaxation(
    raw_outer: dict[str, Any] | None,
    *,
    clear_private: bool,
    clear_sensitive: bool,
) -> dict[str, Any]:
    """Removes capture-level privacy flags from raw_captured JSON only on explicit user relaxation."""
    out = dict(raw_outer or {}) if isinstance(raw_outer, dict) else {}
    keys_to_clear: set[str] = set()
    if clear_private:
        keys_to_clear.update(_PRIVATE_POST_FLAG_KEYS)
    if clear_sensitive:
        keys_to_clear.update(_SENSITIVE_MEDIA_FLAG_KEYS)

    for k in keys_to_clear:
        out.pop(k, None)
    nested = out.get("raw_captured")
    if isinstance(nested, dict):
        cleaned_nested = dict(nested)
        for k in keys_to_clear:
            cleaned_nested.pop(k, None)
        out["raw_captured"] = cleaned_nested
    return out


def classify_post_privacy(
    post: dict[str, Any] | None,
    *,
    settings: Settings | None = None,
    policy: OutboundPrivacyPolicy | None = None,
) -> PostPrivacyClassification:
    """
    Computes conservative post privacy classification across global settings,
    durable post-level privacy columns, metadata flags, and hashtags/user_tags.
    """
    pol = policy or resolve_outbound_privacy_policy(settings)
    local_only = bool(settings.local_only_mode) if settings is not None else False
    global_media_restricted = not pol.allow_media_upload

    sensitive_media = False
    private_post = False
    ambiguous = False

    if isinstance(post, dict):
        if bool(post.get("privacy_is_private")):
            private_post = True
        if bool(post.get("privacy_sensitive_media")):
            sensitive_media = True

        raw_cap = post.get("raw_captured") if isinstance(post.get("raw_captured"), dict) else {}
        nested_raw = raw_cap.get("raw_captured") if isinstance(raw_cap.get("raw_captured"), dict) else {}

        for cand in (post, raw_cap, nested_raw):
            c_priv, c_sens, c_amb = _extract_flags_from_mapping(cand)
            private_post = private_post or c_priv
            sensitive_media = sensitive_media or c_sens
            ambiguous = ambiguous or c_amb

        for tag_key in ("user_tags", "hashtags"):
            t_priv, t_sens = extract_tag_privacy_flags(post.get(tag_key) or [])
            private_post = private_post or t_priv
            sensitive_media = sensitive_media or t_sens

    return PostPrivacyClassification(
        local_only_mode=local_only,
        cloud_media_upload_restricted=(global_media_restricted or sensitive_media or private_post),
        sensitive_media_restricted=sensitive_media,
        private_post_restricted=private_post,
        ambiguous_classification=ambiguous,
    )


def build_similar_post_dependencies(
    similar_posts: Sequence[dict[str, Any]] | None,
    *,
    policy: OutboundPrivacyPolicy | None = None,
) -> list[dict[str, Any]]:
    """
    Returns revision-pinned dependency descriptors for non-restricted similar posts included
    in reconciliation without persisting any private source text in checkpoint metadata.
    """
    pol = policy or OutboundPrivacyPolicy()
    deps_by_id: dict[str, dict[str, Any]] = {}
    for sp in similar_posts or ():
        if not isinstance(sp, dict):
            continue
        sp_id = str(sp.get("id") or "").strip()
        if not sp_id or _is_similar_post_restricted_for_cloud(sp, policy=pol):
            continue
        deps_by_id[sp_id] = {
            "post_id": sp_id,
            "privacy_revision": int(sp.get("privacy_revision") or 1),
            "evidence_revision": int(sp.get("evidence_revision") or 1),
        }
    return [deps_by_id[k] for k in sorted(deps_by_id)]


def validate_similar_post_dependencies(
    db: Any,
    settings: Settings | None,
    dependencies: Sequence[dict[str, Any]] | None,
) -> tuple[bool, str | None, str | None]:
    """
    Fails closed unless every tracked similar-post dependency still exists, remains
    unrestricted for outbound reuse, and retains matching privacy and evidence revisions.
    Returns (is_valid, offending_post_id, failure_reason).
    """
    deps = [d for d in (dependencies or ()) if isinstance(d, dict) and str(d.get("post_id") or "").strip()]
    if not deps:
        return True, None, None
    if db is None:
        first_id = str(deps[0].get("post_id") or "").strip() or None
        return False, first_id, "missing_database"

    pol = resolve_outbound_privacy_policy(settings)
    for dep in deps:
        dep_id = str(dep.get("post_id") or "").strip()
        sp_row = db.get_post(dep_id)
        if sp_row is None:
            return False, dep_id, "similar_post_missing"
        if _is_similar_post_restricted_for_cloud(sp_row, policy=pol):
            return False, dep_id, "similar_post_restricted"
        cur_priv_rev = int(sp_row.get("privacy_revision") or 1)
        cur_ev_rev = int(sp_row.get("evidence_revision") or 1)
        if dep.get("privacy_revision") is not None and cur_priv_rev != int(dep["privacy_revision"]):
            return False, dep_id, "similar_post_privacy_changed"
        if dep.get("evidence_revision") is not None and cur_ev_rev != int(dep["evidence_revision"]):
            return False, dep_id, "similar_post_evidence_changed"
    return True, None, None


def ensure_outbound_dispatch_authorized(
    db: Any,
    settings: Settings,
    *,
    post_id: str | None = None,
    expected_privacy_revision: int | None = None,
    expected_evidence_revision: int | None = None,
    job_lease: Any = None,
    operation: str = "outbound_dispatch",
    similar_post_ids: Sequence[str] = (),
    similar_post_dependencies: Sequence[dict[str, Any]] = (),
    require_post_record: bool = False,
) -> PostPrivacyClassification | None:
    """
    Centralized live pre-dispatch authorization guard executed immediately before any
    external vision, reconciliation, fact-check, web-search, or fallback call.
    Validates current job ownership, persisted privacy & evidence revisions, target privacy
    state, and related-post dependency revisions without holding SQLite write transactions.
    """
    require_strict = bool(
        require_post_record
        or expected_privacy_revision is not None
        or expected_evidence_revision is not None
        or job_lease is not None
    )

    if job_lease is not None:
        if db is None:
            raise PrivacyRevokedMidRunError(
                f"Missing database for lease-verified {operation} dispatch.",
                post_id=post_id,
                operation=operation,
                reason="missing_database",
            )
        if not db.is_job_lease_valid(job_lease):
            from app.db import StaleLeaseError

            raise StaleLeaseError(
                f"Stale or expired lease blocked outbound {operation} dispatch for post {post_id}."
            )

    if db is None:
        if require_strict and post_id:
            raise PrivacyRevokedMidRunError(
                f"Missing database for strict outbound {operation} dispatch.",
                post_id=post_id,
                operation=operation,
                reason="missing_database",
            )
        return None

    target_is_cloud = resolve_target_is_external_cloud(settings)
    live_class: PostPrivacyClassification | None = None

    if post_id:
        live_post = db.get_post(post_id)
        if live_post is None:
            if require_strict:
                raise StaleEvidenceMidRunError(
                    f"Required post record {post_id} missing prior to outbound {operation} dispatch.",
                    post_id=post_id,
                    operation=operation,
                    reason="post_missing",
                )
        else:
            current_priv_rev = int(live_post.get("privacy_revision") or 1)
            current_ev_rev = int(live_post.get("evidence_revision") or 1)
            live_class = classify_post_privacy(live_post, settings=settings)

            if expected_privacy_revision is not None and current_priv_rev != expected_privacy_revision:
                raise PrivacyRevokedMidRunError(
                    f"Privacy state changed mid-run for post {post_id} ({expected_privacy_revision} -> {current_priv_rev}).",
                    post_id=post_id,
                    operation=operation,
                    reason="privacy_revision_changed",
                )

            if expected_evidence_revision is not None and current_ev_rev != expected_evidence_revision:
                raise StaleEvidenceMidRunError(
                    f"Material evidence changed mid-run for post {post_id} ({expected_evidence_revision} -> {current_ev_rev}).",
                    post_id=post_id,
                    operation=operation,
                    reason="evidence_revision_changed",
                )

            op_low = (operation or "").strip().lower()
            is_search_op = op_low in ("web_search", "factcheck", "factcheck_pass", "factcheck_evaluation")

            if live_class.private_post_restricted and (target_is_cloud or is_search_op):
                raise PrivacyRevokedMidRunError(
                    f"Private post restriction active for post {post_id}; outbound {operation} blocked.",
                    post_id=post_id,
                    operation=operation,
                    reason="private_post_restricted",
                )

            if op_low in ("vision", "vision_description") and live_class.derived_media_evidence_restricted and (
                target_is_cloud or live_class.sensitive_media_restricted or live_class.private_post_restricted
            ):
                raise PrivacyRevokedMidRunError(
                    f"Media privacy restriction active for post {post_id}; outbound vision upload blocked.",
                    post_id=post_id,
                    operation=operation,
                    reason="derived_media_evidence_restricted",
                )

    if similar_post_dependencies:
        deps_ok, bad_id, bad_reason = validate_similar_post_dependencies(db, settings, similar_post_dependencies)
        if not deps_ok:
            raise DependencyPrivacyRevokedError(
                f"Related post dependency {bad_id} failed live authorization ({bad_reason}) prior to {operation}.",
                post_id=post_id,
                dependency_post_id=bad_id,
                operation=operation,
                reason=bad_reason or "similar_post_restricted",
            )

    pol = resolve_outbound_privacy_policy(settings)
    checked_ids = {str(d.get("post_id") or "").strip() for d in similar_post_dependencies if isinstance(d, dict)}
    if similar_post_ids and (target_is_cloud or bool(similar_post_dependencies)):
        for sp_id in similar_post_ids:
            if not sp_id or sp_id in checked_ids:
                continue
            sp_row = db.get_post(sp_id)
            if sp_row is None or _is_similar_post_restricted_for_cloud(sp_row, policy=pol):
                raise DependencyPrivacyRevokedError(
                    f"Similar post {sp_id} became privacy-restricted before outbound {operation} dispatch.",
                    post_id=post_id,
                    dependency_post_id=sp_id,
                    operation=operation,
                    reason="similar_post_restricted",
                )

    return live_class


def ensure_outbound_privacy_allowed(
    db: Any,
    settings: Settings,
    *,
    post_id: str | None = None,
    expected_privacy_revision: int | None = None,
    expected_evidence_revision: int | None = None,
    job_lease: Any = None,
    operation: str = "outbound_dispatch",
    similar_post_ids: Sequence[str] = (),
    similar_post_dependencies: Sequence[dict[str, Any]] = (),
    require_post_record: bool = False,
) -> PostPrivacyClassification | None:
    """Compatibility wrapper forwarding to centralized ensure_outbound_dispatch_authorized."""
    return ensure_outbound_dispatch_authorized(
        db,
        settings,
        post_id=post_id,
        expected_privacy_revision=expected_privacy_revision,
        expected_evidence_revision=expected_evidence_revision,
        job_lease=job_lease,
        operation=operation,
        similar_post_ids=similar_post_ids,
        similar_post_dependencies=similar_post_dependencies,
        require_post_record=require_post_record,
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
        if (
            settings.llm_provider.strip().lower() in ("mock", "ollama")
            and not classification.sensitive_media_restricted
            and not classification.private_post_restricted
        ):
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
    """
    pol = policy or resolve_outbound_privacy_policy(settings)
    post_priv = classify_post_privacy(post, settings=settings, policy=pol)
    frags = collect_private_annotation_fragments(post)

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
