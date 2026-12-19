"""Local embeddings (sentence-transformers + deterministic fallback) and sqlite-vec similarity retrieval."""

from __future__ import annotations

import hashlib
import math
import re
import struct
from typing import Any, Callable

import numpy as np

from app.config import Settings
from app.db import Database
from app.logging_setup import get_stage_logger

HASH_DIM = 384
_ST_MODEL_CACHE: dict[tuple[str, bool], Any] = {}


def post_to_embedding_text(post: dict[str, Any]) -> str:
    parts = [
        post.get("caption") or "",
        " ".join(f"#{t}" for t in (post.get("hashtags") or [])),
        post.get("ocr_text") or "",
        post.get("transcript") or "",
        post.get("ai_summary") or "",
        post.get("about") or "",
        post.get("user_reason") or "",
        post.get("user_note") or "",
        " ".join(post.get("user_tags") or []),
        post.get("final_collection") or post.get("suggested_collection") or "",
    ]
    return "\n".join(p.strip() for p in parts if p and p.strip())


def hash_embed_text(text: str, dim: int = HASH_DIM) -> list[float]:
    """Deterministic local n-gram feature-hashing embedding fallback (zero external deps)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if not tokens:
        return vec.tolist()

    for tok in tokens:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 1) & 1) else -1.0
        vec[idx] += sign

    # Character 3-grams for fuzzy lexical similarity
    joined = " ".join(tokens)
    for i in range(max(0, len(joined) - 2)):
        tri = joined[i : i + 3]
        h = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        vec[idx] += 0.35

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return [round(float(x), 6) for x in vec]


def compute_embedding(
    text: str,
    settings: Settings,
    *,
    embed_fn: Callable[[str], list[float]] | None = None,
) -> list[float]:
    if embed_fn is not None:
        return embed_fn(text)

    backend = settings.embedding_backend.lower().strip()
    if backend in ("auto", "sentence_transformers"):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            cache_key = (settings.embedding_model, settings.local_only_mode)
            model = _ST_MODEL_CACHE.get(cache_key)
            if model is None:
                model = SentenceTransformer(
                    settings.embedding_model,
                    local_files_only=settings.local_only_mode,
                )
                _ST_MODEL_CACHE[cache_key] = model
            vec = model.encode(text, normalize_embeddings=True)
            return [float(x) for x in vec]
        except Exception:
            if backend == "sentence_transformers":
                raise
    return hash_embed_text(text)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-9:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _pack_f32(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def sync_post_to_sqlite_vec(db: Database, post_id: str, embedding: list[float]) -> bool:
    """Stores vector in sqlite-vec virtual table when sqlite_vec is available."""
    if not embedding:
        return False
    try:
        import sqlite_vec  # type: ignore

        with db.connect() as conn:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            dim = len(embedding)
            conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS post_vectors USING vec0(post_id TEXT PRIMARY KEY, embedding float[{dim}])"
            )
            conn.execute("DELETE FROM post_vectors WHERE post_id = ?", (post_id,))
            conn.execute(
                "INSERT INTO post_vectors (post_id, embedding) VALUES (?, ?)",
                (post_id, _pack_f32(embedding)),
            )
        db.sqlite_vec_enabled = True
        return True
    except Exception:
        return False


def update_post_embedding(
    db: Database,
    settings: Settings,
    post: dict[str, Any],
    *,
    embed_fn: Callable[[str], list[float]] | None = None,
    job_lease: Any = None,
) -> list[float]:
    text = post_to_embedding_text(post)
    vec = compute_embedding(text, settings, embed_fn=embed_fn)
    db.update_post_fields(post["id"], {"embedding": vec}, job_lease=job_lease)
    sync_post_to_sqlite_vec(db, post["id"], vec)
    return vec


def find_similar_posts(
    db: Database,
    settings: Settings,
    post: dict[str, Any],
    *,
    top_k: int | None = None,
    embed_fn: Callable[[str], list[float]] | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieves the top 3-5 most similar past posts (prioritizing posts with user corrections)
    to include as few-shot examples in the reconciliation prompt.
    """
    k = top_k or settings.max_similar_posts
    log = get_stage_logger("embeddings", post_id=post.get("id"))
    query_text = post_to_embedding_text(post)
    if not query_text.strip():
        return []

    query_vec = compute_embedding(query_text, settings, embed_fn=embed_fn)
    candidates = db.list_posts(limit=500)

    scored: list[tuple[float, dict[str, Any]]] = []
    for cand in candidates:
        if cand["id"] == post.get("id"):
            continue
        if cand.get("status") not in ("analyzed", "needs_review") and not cand.get("final_collection"):
            continue

        cand_vec = cand.get("embedding")
        if not cand_vec:
            cand_text = post_to_embedding_text(cand)
            if not cand_text:
                continue
            cand_vec = compute_embedding(cand_text, settings, embed_fn=embed_fn)

        sim = _cosine_similarity(query_vec, cand_vec)
        # Small boost for posts where the user left explicit corrections or notes
        if cand.get("correction_history") or cand.get("user_note") or cand.get("final_collection"):
            sim += 0.05
        scored.append((sim, cand))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = [item[1] for item in scored[:k]]
    log.info("Retrieved similar posts", extra={"count": len(results)})
    return results
