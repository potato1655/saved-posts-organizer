"""Deterministic fingerprinting and artifact-validated stage checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from app.config import Settings
from app.db import normalize_media_identity_url
from app.pipeline.media import compute_file_sha256, validate_cached_media_file

STAGE_ALGORITHM_VERSIONS: dict[str, str] = {
    "media_retrieval": "2",
    "video_frames": "1",
    "audio_extraction": "1",
    "ocr": "1",
    "audio_analysis": "1",
    "vision": "2",
    "similar_posts": "1",
    "reconcile": "3",
    "collection": "2",
    "factcheck": "4",
    "embedding": "1",
}

REUSABLE_CHECKPOINT_STATUSES = frozenset({"completed", "skipped", "unavailable", "partial"})


def fingerprint_data(data: Any) -> str:
    """Computes a canonical SHA-256 fingerprint for structured JSON-serializable stage inputs/configs."""
    serialized = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def hash_paths(paths: Sequence[Path]) -> list[str]:
    """Returns content SHA-256 digests for existing files in order (or 'missing:<name>' if absent)."""
    digests: list[str] = []
    for p in paths:
        if p.exists() and p.is_file():
            digests.append(compute_file_sha256(p))
        else:
            digests.append(f"missing:{p.name}")
    return digests


def validate_checkpoint_artifacts(
    post_dir: Path,
    artifact_refs: Sequence[str],
    *,
    validate_media: bool = False,
) -> bool:
    """Verifies every referenced local artifact exists safely within the post cache directory."""
    if not artifact_refs:
        return True
    try:
        resolved_dir = post_dir.resolve()
    except OSError:
        return False

    for ref in artifact_refs:
        if not ref:
            return False
        cand = Path(ref)
        try:
            resolved_cand = cand.resolve(strict=True)
            if not resolved_cand.is_file() or resolved_cand.is_symlink():
                return False
            if not resolved_cand.is_relative_to(resolved_dir):
                return False
            if validate_media:
                validate_cached_media_file(resolved_cand)
        except Exception:
            return False
    return True


def select_reusable_checkpoint(
    checkpoints: dict[str, dict[str, Any]],
    stage_key: str,
    *,
    input_fp: str,
    config_fp: str,
    post_dir: Path,
    force_reanalysis: bool = False,
    validate_media_artifacts: bool = False,
) -> dict[str, Any] | None:
    """Returns a checkpoint dict if and only if inputs, config, version, and local artifacts still match."""
    if force_reanalysis:
        return None
    cp = checkpoints.get(stage_key)
    if not cp:
        return None
    if cp.get("status") not in REUSABLE_CHECKPOINT_STATUSES:
        return None
    if cp.get("algorithm_version") != STAGE_ALGORITHM_VERSIONS.get(stage_key):
        return None
    if cp.get("input_fingerprint") != input_fp:
        return None
    if cp.get("config_fingerprint") != config_fp:
        return None
    artifact_refs = list(cp.get("artifact_refs") or [])
    if not validate_checkpoint_artifacts(post_dir, artifact_refs, validate_media=validate_media_artifacts):
        return None
    return cp


def normalize_media_urls_for_fingerprint(media_urls: Sequence[Any]) -> list[dict[str, Any]]:
    """Normalizes media items for checkpoint fingerprinting so signed URL refreshes do not churn."""
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(media_urls or []):
        if isinstance(item, str):
            normalized.append({"url": normalize_media_identity_url(item), "kind": "unknown", "index": idx})
        elif isinstance(item, dict):
            normalized.append(
                {
                    "url": normalize_media_identity_url(str(item.get("url") or "")),
                    "kind": str(item.get("kind") or "unknown").lower(),
                    "index": int(item.get("index") if item.get("index") is not None else idx),
                }
            )
    return normalized


def active_llm_descriptor(settings: Settings, *, modality: str = "text") -> tuple[str, str]:
    mode = (settings.llm_provider or "gemini").strip().lower()
    if mode == "mock":
        return "mock", "mock-deterministic-v1"
    if settings.local_only_mode or mode == "ollama":
        if not settings.ollama_enabled:
            return "none", "disabled"
        return "ollama", (settings.ollama_model if modality == "vision" else settings.ollama_text_model)
    return "gemini", settings.gemini_model
