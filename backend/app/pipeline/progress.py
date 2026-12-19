"""Structured per-post pipeline progress tracking across all 10 analysis stages."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Literal

StageStatus = Literal[
    "pending",
    "running",
    "completed",
    "partial",
    "skipped",
    "unavailable",
    "failed",
]

PIPELINE_STAGES: tuple[tuple[str, str], ...] = (
    ("capture", "Capture & persistence"),
    ("media", "Media retrieval & caching"),
    ("ocr", "OCR text extraction"),
    ("audio", "Audio & speech transcription"),
    ("vision", "Visual description"),
    ("similar_posts", "Similar-post retrieval"),
    ("reconcile", "AI signal reconciliation"),
    ("collection", "Collection suggestion"),
    ("factcheck", "Independent fact-check"),
    ("finalize", "Final persistence & indexing"),
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_initial_progress(
    *,
    captured_at: str | None = None,
    capture_detail: str = "Raw post persisted and queued for analysis.",
) -> dict[str, Any]:
    now = captured_at or _now_iso()
    stages = []
    for key, label in PIPELINE_STAGES:
        if key == "capture":
            stages.append(
                {
                    "key": key,
                    "label": label,
                    "status": "completed",
                    "started_at": now,
                    "completed_at": now,
                    "detail": capture_detail,
                }
            )
        else:
            stages.append(
                {
                    "key": key,
                    "label": label,
                    "status": "pending",
                    "started_at": None,
                    "completed_at": None,
                    "detail": "Waiting in queue.",
                }
            )
    return {
        "current_stage": "queued",
        "updated_at": now,
        "legacy_inferred": False,
        "reusable_checkpoints_enabled": False,
        "stages": stages,
    }


def normalize_analysis_progress(post: dict[str, Any]) -> dict[str, Any]:
    """
    Returns persisted analysis_progress when present, or derives an accurate
    non-fabricated stage map from legacy post rows created before this migration.
    """
    raw = post.get("analysis_progress")
    if isinstance(raw, dict) and isinstance(raw.get("stages"), list) and raw["stages"]:
        res = dict(raw)
        res.setdefault("legacy_inferred", False)
        res.setdefault("reusable_checkpoints_enabled", False)
        return res

    status = str(post.get("status") or "pending_analysis")
    created_at = post.get("created_at")
    analyzed_at = post.get("analyzed_at")
    updated_at = post.get("updated_at") or created_at
    unavailable = set(post.get("unavailable_layers") or [])

    progress = build_initial_progress(captured_at=created_at)
    if status == "pending_analysis":
        return progress

    if status == "analyzing":
        progress["current_stage"] = "media"
        for st in progress["stages"]:
            if st["key"] == "media":
                st["status"] = "running"
                st["started_at"] = updated_at
                st["detail"] = "Analysis running."
        return progress

    if status == "failed":
        progress["current_stage"] = "failed"
        progress["updated_at"] = updated_at
        for st in progress["stages"]:
            if st["key"] != "capture":
                st["status"] = "failed"
                st["detail"] = post.get("last_error") or "Analysis failed prior to stage tracking."
        return progress

    # Legacy analyzed / needs_review post without stored stage map
    progress["current_stage"] = "needs_review" if status == "needs_review" else "completed"
    progress["updated_at"] = analyzed_at or updated_at
    progress["legacy_inferred"] = True
    progress["reusable_checkpoints_enabled"] = False
    has_media = bool(post.get("media_paths"))
    for st in progress["stages"]:
        key = st["key"]
        if key == "capture":
            continue
        st["started_at"] = analyzed_at or updated_at
        st["completed_at"] = analyzed_at or updated_at
        if key == "media":
            if "thumbnail_only" in unavailable:
                st["status"] = "partial"
                st["detail"] = "Thumbnail available; Reel video unavailable."
            elif "visual_analysis" in unavailable:
                st["status"] = "unavailable"
                st["detail"] = "Media unavailable."
            elif not has_media:
                st["status"] = "skipped"
                st["detail"] = "No media cached."
            else:
                st["status"] = "completed"
                st["detail"] = f"{len(post.get('media_paths') or [])} media asset(s) cached."
        elif key == "ocr":
            if "ocr" in unavailable:
                st["status"] = "unavailable"
                st["detail"] = "OCR skipped (media unavailable)."
            elif not has_media:
                st["status"] = "skipped"
                st["detail"] = "No visual media for OCR."
            else:
                st["status"] = "completed"
                st["detail"] = "OCR text extracted." if post.get("ocr_text") else "OCR completed; no text found."
        elif key == "audio":
            audio_cls = post.get("audio_classification") or "none"
            if "audio_classification" in unavailable or audio_cls == "unavailable":
                st["status"] = "unavailable"
                st["detail"] = "Video/audio media unavailable."
            elif audio_cls == "none":
                st["status"] = "skipped"
                st["detail"] = "No audio stream present."
            else:
                st["status"] = "completed"
                st["detail"] = f"Audio classified as {audio_cls}."
        elif key == "vision":
            if "visual_analysis" in unavailable:
                st["status"] = "unavailable"
                st["detail"] = "Visual analysis unavailable."
            elif "thumbnail_only" in unavailable:
                st["status"] = "partial"
                st["detail"] = "Thumbnail described; video frames unavailable."
            elif not post.get("visual_descriptions"):
                st["status"] = "skipped"
                st["detail"] = "No visual assets described."
            else:
                st["status"] = "completed"
                st["detail"] = "Visual descriptions recorded."
        elif key == "factcheck":
            fc_status = post.get("fact_check_status") or "not_applicable"
            if fc_status == "skipped_local_only":
                st["status"] = "skipped"
                st["detail"] = "Fact-check skipped because LOCAL_ONLY_MODE is enabled."
            elif fc_status == "skipped_privacy_restricted":
                st["status"] = "skipped"
                st["detail"] = "Fact-check withheld by outbound privacy policy."
            elif fc_status == "skipped_unusable_query":
                st["status"] = "skipped"
                st["detail"] = "No evaluable search queries remained after privacy/URL sanitization."
            elif fc_status == "not_applicable":
                st["status"] = "skipped"
                st["detail"] = "No checkable factual claims."
            elif fc_status == "partially_checked":
                st["status"] = "partial"
                st["detail"] = f"Partially checked {len(post.get('fact_check_results') or [])} claim(s)."
            elif fc_status == "error":
                st["status"] = "failed"
                st["detail"] = "Fact-check error."
            else:
                st["status"] = "completed"
                st["detail"] = f"Checked {len(post.get('fact_check_results') or [])} claim(s)."
        else:
            st["status"] = "completed"
            st["detail"] = "Inferred from historical record (pre-stage-telemetry; no reusable checkpoint)."
    return progress


class PipelineProgressTracker:
    """Persists per-stage transitions to SQLite as the pipeline executes."""

    def __init__(
        self,
        db: Any,
        post_id: str,
        captured_at: str | None = None,
        *,
        job_lease: Any = None,
    ) -> None:
        self._db = db
        self._post_id = post_id
        self._job_lease = job_lease
        self._state = build_initial_progress(
            captured_at=captured_at,
            capture_detail="Raw post metadata persisted.",
        )
        self._active_key: str | None = None
        self._persist()

    def _stage(self, key: str) -> dict[str, Any]:
        for st in self._state["stages"]:
            if st["key"] == key:
                return st
        raise KeyError(f"Unknown pipeline stage: {key}")

    def _persist(self) -> None:
        self._state["updated_at"] = _now_iso()
        self._db.update_post_fields(
            self._post_id,
            {"analysis_progress": deepcopy(self._state)},
            job_lease=self._job_lease,
        )

    def start_stage(self, key: str, detail: str) -> None:
        now = _now_iso()
        st = self._stage(key)
        st["status"] = "running"
        st["started_at"] = st["started_at"] or now
        st["completed_at"] = None
        st["detail"] = detail
        self._state["current_stage"] = key
        self._active_key = key
        self._persist()

    def finish_stage(self, key: str, status: StageStatus, detail: str) -> None:
        now = _now_iso()
        st = self._stage(key)
        st["started_at"] = st["started_at"] or now
        st["completed_at"] = now
        st["status"] = status
        st["detail"] = detail
        if self._active_key == key:
            self._active_key = None
        self._persist()

    def complete_pipeline(self, final_stage_label: str) -> dict[str, Any]:
        self._state["current_stage"] = final_stage_label
        self._active_key = None
        self._persist()
        return deepcopy(self._state)

    def fail_active_stage(self, error_msg: str) -> dict[str, Any]:
        now = _now_iso()
        target_key = self._active_key
        if target_key is None:
            # Find first pending stage if failure occurred before start_stage
            for st in self._state["stages"]:
                if st["status"] in ("running", "pending"):
                    target_key = st["key"]
                    break
        if target_key is not None:
            st = self._stage(target_key)
            st["started_at"] = st["started_at"] or now
            st["completed_at"] = now
            st["status"] = "failed"
            st["detail"] = error_msg
            self._state["current_stage"] = target_key
        self._active_key = None
        self._persist()
        return deepcopy(self._state)
