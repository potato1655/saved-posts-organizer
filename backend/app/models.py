"""Pydantic domain and API models."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


def normalize_completeness_flag(value: Any) -> bool | None:
    """
    Strictly parses capture completeness flags without treating arbitrary non-empty strings
    or coerced truthy values (e.g. 'yes', '1', 123, {}) as True.
    Returns True, False, or None (unknown/invalid).
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm == "true":
            return True
        if norm == "false":
            return False
        return None
    return None


PostStatus = Literal[
    "pending_analysis",
    "analyzing",
    "analyzed",
    "needs_review",
    "failed",
]

FactCheckStatus = Literal[
    "not_applicable",
    "pending",
    "checked",
    "partially_checked",
    "unavailable",
    "deferred",
    "failed",
    "skipped",
    "skipped_local_only",
    "skipped_privacy_restricted",
    "skipped_unusable_query",
    "error",
]


class CommentItem(BaseModel):
    author: str = ""
    text: str = ""
    likes: int = 0


class MediaItem(BaseModel):
    url: str
    kind: Literal["image", "video", "unknown"] = "unknown"
    index: int = 0


class PostCaptureRequest(BaseModel):
    url: str = Field(..., min_length=1)
    platform: str = "instagram"
    shortcode: str | None = None
    platform_post_id: str | None = None
    author: str | None = None
    caption: str | None = None
    hashtags: list[str] = Field(default_factory=list)
    posted_at: str | None = None
    top_comments: list[CommentItem | dict[str, Any] | str] = Field(default_factory=list)
    media_urls: list[str | MediaItem | dict[str, Any]] = Field(default_factory=list)
    unsupported_media: list[dict[str, Any]] = Field(default_factory=list)
    media_type: str = "unknown"
    existing_collections: list[str] = Field(default_factory=list)
    source: str = "saved_tab"  # saved_tab | save_click | fixture | manual
    capture_complete: bool | None = None
    media_complete: bool | None = None
    caption_complete: bool | None = None
    comments_complete: bool | None = None
    raw_captured: dict[str, Any] = Field(default_factory=dict)

    @field_validator("capture_complete", "media_complete", "caption_complete", "comments_complete", mode="before")
    @classmethod
    def _validate_completeness_flags(cls, value: Any) -> bool | None:
        return normalize_completeness_flag(value)


class FactCheckSource(BaseModel):
    title: str = ""
    url: str = ""
    snippet: str = ""


class FactCheckClaimResult(BaseModel):
    claim: str
    verdict: Literal["supported", "disputed", "unverifiable"]
    explanation: str = ""
    sources: list[FactCheckSource] = Field(default_factory=list)
    checked_at: str = ""


class CorrectionRecord(BaseModel):
    id: int
    post_id: str
    version: int
    previous: dict[str, Any]
    updated: dict[str, Any]
    user_note: str | None = None
    user_reason: str | None = None
    user_tags: list[str] = Field(default_factory=list)
    final_collection: str | None = None
    created_at: str


class PostUpdateRequest(BaseModel):
    user_note: str | None = None
    user_reason: str | None = None
    user_tags: list[str] | None = None
    final_collection: str | None = None
    reanalyze: bool = False
    is_private: bool | None = None
    sensitive_media: bool | None = None
    confirm_privacy_relaxation: bool = False


class PostPrivacyUpdateRequest(BaseModel):
    is_private: bool | None = None
    sensitive_media: bool | None = None
    confirm_privacy_relaxation: bool = False
    reanalyze: bool = False


class ConfirmMoveRequest(BaseModel):
    collection_name: str = Field(..., min_length=1)
    confirmed_by_user: bool = False


class PipelineStageModel(BaseModel):
    key: str
    label: str
    status: str
    started_at: str | None = None
    completed_at: str | None = None
    detail: str = ""


class AnalysisProgressModel(BaseModel):
    current_stage: str = "queued"
    updated_at: str | None = None
    stages: list[PipelineStageModel] = Field(default_factory=list)


class PostResponse(BaseModel):
    id: str
    url: str
    platform: str
    shortcode: str | None = None
    platform_post_id: str | None = None
    author: str | None = None
    caption: str | None = None
    hashtags: list[str] = Field(default_factory=list)
    posted_at: str | None = None
    top_comments: list[Any] = Field(default_factory=list)
    media_urls: list[Any] = Field(default_factory=list)
    media_type: str = "unknown"
    media_paths: list[str] = Field(default_factory=list)
    extracted_text: str | None = None
    ocr_text: str | None = None
    transcript: str | None = None
    audio_classification: str | None = None
    visual_descriptions: list[str] = Field(default_factory=list)
    ai_summary: str | None = None
    about: str | None = None
    tags: list[str] = Field(default_factory=list)
    content_type: str | None = None
    why_saved: str | None = None
    claims: list[str] = Field(default_factory=list)
    fact_check_results: list[FactCheckClaimResult] = Field(default_factory=list)
    fact_check_status: str = "not_applicable"
    signals_mismatch: bool = False
    signals_mismatch_reason: str | None = None
    confidence: float | None = None
    suggested_collection: str | None = None
    user_note: str | None = None
    user_reason: str | None = None
    user_tags: list[str] = Field(default_factory=list)
    final_collection: str | None = None
    move_confirmed: bool = False
    moved_at: str | None = None
    status: str = "pending_analysis"
    last_error: str | None = None
    reanalysis_in_progress: bool = False
    reanalysis_last_error: str | None = None
    previous_analysis: dict[str, Any] | None = None
    edit_revision: int = 0
    evidence_revision: int = 1
    analysis_evidence_revision: int = 0
    analysis_stale: bool = False
    evidence_changed: bool = False
    privacy_is_private: bool = False
    privacy_sensitive_media: bool = False
    privacy_revision: int = 1
    unavailable_layers: list[str] = Field(default_factory=list)
    analysis_progress: AnalysisProgressModel | dict[str, Any] | None = None
    created_at: str
    updated_at: str
    analyzed_at: str | None = None
    correction_history: list[CorrectionRecord] = Field(default_factory=list)


class CollectionCreateRequest(BaseModel):
    name: str = Field(..., min_length=1)
    description: str | None = None
    is_existing_instagram: bool = True


class CollectionResponse(BaseModel):
    id: int
    name: str
    description: str | None = None
    is_existing_instagram: bool = True
    post_count: int = 0
    created_at: str


class HealthResponse(BaseModel):
    status: str
    db_ok: bool
    provider_mode: str
    queue_depth: int
    debug_mode: bool
    local_only_mode: bool = False
    auth_required: bool = True
