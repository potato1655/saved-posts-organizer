"""SQLite database initialization, schema, and data-access helpers."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from app.models import PostCaptureRequest
from app.pipeline.progress import build_initial_progress, normalize_analysis_progress


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


class Database:
    """Thin, explicit SQLite repository for posts, jobs, corrections, collections, and usage."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.sqlite_vec_enabled = False

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS posts (
                    id TEXT PRIMARY KEY,
                    url TEXT NOT NULL UNIQUE,
                    platform TEXT NOT NULL DEFAULT 'instagram',
                    shortcode TEXT,
                    author TEXT,
                    caption TEXT,
                    hashtags_json TEXT NOT NULL DEFAULT '[]',
                    posted_at TEXT,
                    top_comments_json TEXT NOT NULL DEFAULT '[]',
                    media_urls_json TEXT NOT NULL DEFAULT '[]',
                    media_type TEXT NOT NULL DEFAULT 'unknown',
                    raw_captured_json TEXT NOT NULL DEFAULT '{}',
                    media_paths_json TEXT NOT NULL DEFAULT '[]',
                    extracted_text TEXT,
                    ocr_text TEXT,
                    transcript TEXT,
                    audio_classification TEXT,
                    visual_descriptions_json TEXT NOT NULL DEFAULT '[]',
                    ai_summary TEXT,
                    about TEXT,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    content_type TEXT,
                    why_saved TEXT,
                    claims_json TEXT NOT NULL DEFAULT '[]',
                    fact_check_json TEXT NOT NULL DEFAULT '[]',
                    fact_check_status TEXT NOT NULL DEFAULT 'not_applicable',
                    signals_mismatch INTEGER NOT NULL DEFAULT 0,
                    signals_mismatch_reason TEXT,
                    confidence REAL,
                    suggested_collection TEXT,
                    user_note TEXT,
                    user_reason TEXT,
                    user_tags_json TEXT NOT NULL DEFAULT '[]',
                    final_collection TEXT,
                    move_confirmed INTEGER NOT NULL DEFAULT 0,
                    moved_at TEXT,
                    status TEXT NOT NULL DEFAULT 'pending_analysis',
                    last_error TEXT,
                    embedding_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    analyzed_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_posts_status ON posts(status);
                CREATE INDEX IF NOT EXISTS idx_posts_url ON posts(url);

                CREATE TABLE IF NOT EXISTS correction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    version INTEGER NOT NULL,
                    previous_json TEXT NOT NULL,
                    updated_json TEXT NOT NULL,
                    user_note TEXT,
                    user_reason TEXT,
                    user_tags_json TEXT NOT NULL DEFAULT '[]',
                    final_collection TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_corrections_post_id ON correction_history(post_id);

                CREATE TABLE IF NOT EXISTS collections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT,
                    is_existing_instagram INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analysis_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    job_type TEXT NOT NULL DEFAULT 'full_analysis',
                    status TEXT NOT NULL DEFAULT 'queued',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 5,
                    next_run_at TEXT NOT NULL,
                    last_error TEXT,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_status_next ON analysis_jobs(status, next_run_at);

                CREATE TABLE IF NOT EXISTS usage_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    month_key TEXT NOT NULL,
                    day_key TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    requests_count INTEGER NOT NULL DEFAULT 1,
                    tokens_used INTEGER NOT NULL DEFAULT 0,
                    action_type TEXT NOT NULL DEFAULT 'llm_call',
                    post_id TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_usage_month ON usage_ledger(month_key, action_type);
                CREATE INDEX IF NOT EXISTS idx_usage_day ON usage_ledger(day_key, action_type);

                CREATE TABLE IF NOT EXISTS provider_call_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post_id TEXT,
                    operation TEXT NOT NULL DEFAULT 'llm_call',
                    provider TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    actual_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_input_tokens INTEGER NOT NULL DEFAULT 0,
                    error_category TEXT,
                    http_status INTEGER,
                    retry_after_seconds REAL,
                    used_fallback INTEGER NOT NULL DEFAULT 0,
                    sanitized_error TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_provider_events_created ON provider_call_events(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_provider_events_post ON provider_call_events(post_id);
                CREATE INDEX IF NOT EXISTS idx_provider_events_provider ON provider_call_events(provider, outcome);

                CREATE TABLE IF NOT EXISTS dashboard_bootstrap_tokens (
                    token_hash TEXT PRIMARY KEY,
                    origin TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    used_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dashboard_sessions (
                    session_hash TEXT PRIMARY KEY,
                    csrf_token TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(posts)").fetchall()}
            if "unavailable_layers_json" not in cols:
                conn.execute(
                    "ALTER TABLE posts ADD COLUMN unavailable_layers_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "analysis_progress_json" not in cols:
                conn.execute(
                    "ALTER TABLE posts ADD COLUMN analysis_progress_json TEXT NOT NULL DEFAULT '{}'"
                )

    def ping(self) -> bool:
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1;").fetchone()
            return True
        except sqlite3.Error:
            return False

    def row_to_post_dict(self, row: sqlite3.Row, include_history: bool = True) -> dict[str, Any]:
        post_id = row["id"]
        history: list[dict[str, Any]] = []
        if include_history:
            history = self.get_correction_history(post_id)

        post_dict = {
            "id": post_id,
            "url": row["url"],
            "platform": row["platform"],
            "shortcode": row["shortcode"],
            "author": row["author"],
            "caption": row["caption"],
            "hashtags": _json_loads(row["hashtags_json"], []),
            "posted_at": row["posted_at"],
            "top_comments": _json_loads(row["top_comments_json"], []),
            "media_urls": _json_loads(row["media_urls_json"], []),
            "media_type": row["media_type"],
            "raw_captured": _json_loads(row["raw_captured_json"], {}),
            "media_paths": _json_loads(row["media_paths_json"], []),
            "extracted_text": row["extracted_text"],
            "ocr_text": row["ocr_text"],
            "transcript": row["transcript"],
            "audio_classification": row["audio_classification"],
            "visual_descriptions": _json_loads(row["visual_descriptions_json"], []),
            "ai_summary": row["ai_summary"],
            "about": row["about"],
            "tags": _json_loads(row["tags_json"], []),
            "content_type": row["content_type"],
            "why_saved": row["why_saved"],
            "claims": _json_loads(row["claims_json"], []),
            "fact_check_results": _json_loads(row["fact_check_json"], []),
            "fact_check_status": row["fact_check_status"],
            "signals_mismatch": bool(row["signals_mismatch"]),
            "signals_mismatch_reason": row["signals_mismatch_reason"],
            "confidence": row["confidence"],
            "suggested_collection": row["suggested_collection"],
            "user_note": row["user_note"],
            "user_reason": row["user_reason"],
            "user_tags": _json_loads(row["user_tags_json"], []),
            "final_collection": row["final_collection"],
            "move_confirmed": bool(row["move_confirmed"]),
            "moved_at": row["moved_at"],
            "status": row["status"],
            "last_error": row["last_error"],
            "unavailable_layers": _json_loads(row["unavailable_layers_json"], []),
            "analysis_progress": _json_loads(row["analysis_progress_json"], {}),
            "embedding": _json_loads(row["embedding_json"], None),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "analyzed_at": row["analyzed_at"],
            "correction_history": history,
        }
        post_dict["analysis_progress"] = normalize_analysis_progress(post_dict)
        return post_dict

    def upsert_captured_post(self, payload: PostCaptureRequest) -> tuple[dict[str, Any], bool]:
        """Stores raw post immediately before any analysis. Returns (post_dict, is_new)."""
        now = utc_now_iso()
        normalized_url = payload.url.strip().rstrip("/")
        raw_dump = payload.model_dump()
        with self.connect() as conn:
            for col_name in payload.existing_collections:
                clean = col_name.strip()
                if clean:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO collections (name, is_existing_instagram, created_at)
                        VALUES (?, 1, ?)
                        """,
                        (clean, now),
                    )

            existing = conn.execute("SELECT * FROM posts WHERE url = ?", (normalized_url,)).fetchone()
            if existing is None:
                post_id = str(uuid.uuid4())
                initial_progress = build_initial_progress(captured_at=now)
                conn.execute(
                    """
                    INSERT INTO posts (
                        id, url, platform, shortcode, author, caption, hashtags_json,
                        posted_at, top_comments_json, media_urls_json, media_type,
                        raw_captured_json, analysis_progress_json, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_analysis', ?, ?)
                    """,
                    (
                        post_id,
                        normalized_url,
                        payload.platform,
                        payload.shortcode,
                        payload.author,
                        payload.caption,
                        _json_dumps(payload.hashtags),
                        payload.posted_at,
                        _json_dumps([c.model_dump() if hasattr(c, "model_dump") else c for c in payload.top_comments]),
                        _json_dumps([m.model_dump() if hasattr(m, "model_dump") else m for m in payload.media_urls]),
                        payload.media_type,
                        _json_dumps(raw_dump),
                        _json_dumps(initial_progress),
                        now,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
                return self.row_to_post_dict(row), True

            # Update raw captured metadata if new fields arrived, preserving user notes and analysis
            post_id = existing["id"]
            conn.execute(
                """
                UPDATE posts
                SET shortcode = COALESCE(?, shortcode),
                    author = COALESCE(?, author),
                    caption = COALESCE(?, caption),
                    hashtags_json = CASE WHEN ? != '[]' THEN ? ELSE hashtags_json END,
                    posted_at = COALESCE(?, posted_at),
                    top_comments_json = CASE WHEN ? != '[]' THEN ? ELSE top_comments_json END,
                    media_urls_json = CASE WHEN ? != '[]' THEN ? ELSE media_urls_json END,
                    media_type = CASE WHEN ? != 'unknown' THEN ? ELSE media_type END,
                    raw_captured_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    payload.shortcode,
                    payload.author,
                    payload.caption,
                    _json_dumps(payload.hashtags),
                    _json_dumps(payload.hashtags),
                    payload.posted_at,
                    _json_dumps([c.model_dump() if hasattr(c, "model_dump") else c for c in payload.top_comments]),
                    _json_dumps([c.model_dump() if hasattr(c, "model_dump") else c for c in payload.top_comments]),
                    _json_dumps([m.model_dump() if hasattr(m, "model_dump") else m for m in payload.media_urls]),
                    _json_dumps([m.model_dump() if hasattr(m, "model_dump") else m for m in payload.media_urls]),
                    payload.media_type,
                    payload.media_type,
                    _json_dumps(raw_dump),
                    now,
                    post_id,
                ),
            )
            row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return self.row_to_post_dict(row), False

    def get_post(self, post_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return self.row_to_post_dict(row) if row else None

    def get_post_by_url(self, url: str) -> dict[str, Any] | None:
        normalized_url = url.strip().rstrip("/")
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM posts WHERE url = ?", (normalized_url,)).fetchone()
            return self.row_to_post_dict(row) if row else None

    def list_posts(self, status: str | None = None, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM posts WHERE status = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (status, limit, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM posts ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            return [self.row_to_post_dict(r) for r in rows]

    def update_post_fields(self, post_id: str, fields: dict[str, Any]) -> dict[str, Any] | None:
        if not fields:
            return self.get_post(post_id)
        json_map = {
            "hashtags": "hashtags_json",
            "top_comments": "top_comments_json",
            "media_urls": "media_urls_json",
            "raw_captured": "raw_captured_json",
            "media_paths": "media_paths_json",
            "visual_descriptions": "visual_descriptions_json",
            "tags": "tags_json",
            "claims": "claims_json",
            "fact_check_results": "fact_check_json",
            "user_tags": "user_tags_json",
            "unavailable_layers": "unavailable_layers_json",
            "analysis_progress": "analysis_progress_json",
            "embedding": "embedding_json",
        }
        assignments: list[str] = []
        values: list[Any] = []
        for k, v in fields.items():
            if k in json_map:
                assignments.append(f"{json_map[k]} = ?")
                values.append(_json_dumps(v) if v is not None else None)
            elif k == "signals_mismatch":
                assignments.append("signals_mismatch = ?")
                values.append(1 if v else 0)
            elif k == "move_confirmed":
                assignments.append("move_confirmed = ?")
                values.append(1 if v else 0)
            else:
                assignments.append(f"{k} = ?")
                values.append(v)

        assignments.append("updated_at = ?")
        values.append(utc_now_iso())
        values.append(post_id)

        sql = f"UPDATE posts SET {', '.join(assignments)} WHERE id = ?"
        with self.connect() as conn:
            conn.execute(sql, values)
        return self.get_post(post_id)

    def add_correction_history(
        self,
        post_id: str,
        previous: dict[str, Any],
        updated: dict[str, Any],
        user_note: str | None,
        user_reason: str | None,
        user_tags: list[str],
        final_collection: str | None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM correction_history WHERE post_id = ?",
                (post_id,),
            ).fetchone()
            next_version = int(row["max_ver"]) + 1
            cur = conn.execute(
                """
                INSERT INTO correction_history (
                    post_id, version, previous_json, updated_json,
                    user_note, user_reason, user_tags_json, final_collection, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post_id,
                    next_version,
                    _json_dumps(previous),
                    _json_dumps(updated),
                    user_note,
                    user_reason,
                    _json_dumps(user_tags),
                    final_collection,
                    now,
                ),
            )
            inserted_id = cur.lastrowid
            rec = conn.execute("SELECT * FROM correction_history WHERE id = ?", (inserted_id,)).fetchone()
            return self._row_to_correction(rec)

    def get_correction_history(self, post_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM correction_history WHERE post_id = ? ORDER BY version ASC",
                (post_id,),
            ).fetchall()
            return [self._row_to_correction(r) for r in rows]

    def _row_to_correction(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "post_id": row["post_id"],
            "version": row["version"],
            "previous": _json_loads(row["previous_json"], {}),
            "updated": _json_loads(row["updated_json"], {}),
            "user_note": row["user_note"],
            "user_reason": row["user_reason"],
            "user_tags": _json_loads(row["user_tags_json"], []),
            "final_collection": row["final_collection"],
            "created_at": row["created_at"],
        }

    # --- Collections ---
    def ensure_collection(self, name: str, description: str | None = None, is_existing_instagram: bool = True) -> dict[str, Any]:
        clean = name.strip()
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO collections (name, description, is_existing_instagram, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (clean, description, 1 if is_existing_instagram else 0, now),
            )
            row = conn.execute("SELECT * FROM collections WHERE name = ?", (clean,)).fetchone()
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM posts WHERE final_collection = ? OR suggested_collection = ?",
                (clean, clean),
            ).fetchone()
            return {
                "id": row["id"],
                "name": row["name"],
                "description": row["description"],
                "is_existing_instagram": bool(row["is_existing_instagram"]),
                "post_count": int(count_row["cnt"]),
                "created_at": row["created_at"],
            }

    def list_collections(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM collections ORDER BY name ASC").fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                count_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM posts WHERE final_collection = ? OR suggested_collection = ?",
                    (row["name"], row["name"]),
                ).fetchone()
                out.append(
                    {
                        "id": row["id"],
                        "name": row["name"],
                        "description": row["description"],
                        "is_existing_instagram": bool(row["is_existing_instagram"]),
                        "post_count": int(count_row["cnt"]),
                        "created_at": row["created_at"],
                    }
                )
            return out

    # --- Job Queue ---
    def enqueue_job(
        self,
        post_id: str,
        job_type: str = "full_analysis",
        max_attempts: int = 5,
        payload: dict[str, Any] | None = None,
    ) -> int:
        now = utc_now_iso()
        with self.connect() as conn:
            # Avoid duplicate queued/running jobs for the same post & type
            existing = conn.execute(
                """
                SELECT id FROM analysis_jobs
                WHERE post_id = ? AND job_type = ? AND status IN ('queued', 'retry_wait', 'running')
                """,
                (post_id, job_type),
            ).fetchone()
            if existing:
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO analysis_jobs (
                    post_id, job_type, status, attempts, max_attempts, next_run_at, payload_json, created_at, updated_at
                ) VALUES (?, ?, 'queued', 0, ?, ?, ?, ?, ?)
                """,
                (post_id, job_type, max_attempts, now, _json_dumps(payload or {}), now, now),
            )
            return int(cur.lastrowid)

    def fetch_due_job(self) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM analysis_jobs
                WHERE status IN ('queued', 'retry_wait') AND next_run_at <= ?
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (now,),
            ).fetchone()
            if not row:
                return None
            conn.execute(
                "UPDATE analysis_jobs SET status = 'running', attempts = attempts + 1, updated_at = ? WHERE id = ?",
                (now, row["id"]),
            )
            updated = conn.execute("SELECT * FROM analysis_jobs WHERE id = ?", (row["id"],)).fetchone()
            return dict(updated)

    def complete_job(self, job_id: int) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "UPDATE analysis_jobs SET status = 'completed', last_error = NULL, updated_at = ? WHERE id = ?",
                (now, job_id),
            )

    def reschedule_job(self, job_id: int, next_run_at: str, error_msg: str, failed_permanently: bool = False) -> None:
        now = utc_now_iso()
        new_status = "failed" if failed_permanently else "retry_wait"
        with self.connect() as conn:
            conn.execute(
                "UPDATE analysis_jobs SET status = ?, next_run_at = ?, last_error = ?, updated_at = ? WHERE id = ?",
                (new_status, next_run_at, error_msg, now, job_id),
            )

    def queue_depth(self) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM analysis_jobs WHERE status IN ('queued', 'retry_wait', 'running')"
            ).fetchone()
            return int(row["cnt"])

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM analysis_jobs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    # --- Dashboard Optimized Queries ---
    def get_dashboard_counts(self) -> dict[str, Any]:
        post_counts = {
            "total": 0,
            "pending_analysis": 0,
            "analyzing": 0,
            "analyzed": 0,
            "needs_review": 0,
            "failed": 0,
            "incomplete_media": 0,
        }
        job_counts = {
            "queued": 0,
            "running": 0,
            "retry_wait": 0,
            "completed": 0,
            "failed": 0,
            "queue_depth": 0,
        }
        with self.connect() as conn:
            for r in conn.execute("SELECT status, COUNT(*) AS cnt FROM posts GROUP BY status").fetchall():
                cnt = int(r["cnt"])
                post_counts["total"] += cnt
                st = r["status"]
                if st in post_counts:
                    post_counts[st] = cnt
            inc = conn.execute(
                "SELECT COUNT(*) AS cnt FROM posts WHERE unavailable_layers_json != '[]'"
            ).fetchone()
            post_counts["incomplete_media"] = int(inc["cnt"]) if inc else 0

            platform_counts: dict[str, int] = {}
            for r in conn.execute("SELECT platform, COUNT(*) AS cnt FROM posts GROUP BY platform").fetchall():
                platform_counts[str(r["platform"] or "unknown")] = int(r["cnt"])

            for r in conn.execute("SELECT status, COUNT(*) AS cnt FROM analysis_jobs GROUP BY status").fetchall():
                st = r["status"]
                cnt = int(r["cnt"])
                if st in job_counts:
                    job_counts[st] = cnt
            job_counts["queue_depth"] = job_counts["queued"] + job_counts["running"] + job_counts["retry_wait"]
        return {"posts": post_counts, "jobs": job_counts, "platforms": platform_counts}

    def list_post_summaries(
        self,
        *,
        status: str | None = None,
        platform: str | None = None,
        query: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where_parts: list[str] = []
        params: list[Any] = []

        if platform and platform != "all":
            where_parts.append("LOWER(COALESCE(platform, '')) = ?")
            params.append(platform.strip().lower())

        if status and status != "all":
            if status == "incomplete_media":
                where_parts.append("unavailable_layers_json != '[]'")
            else:
                where_parts.append("status = ?")
                params.append(status)

        if query and query.strip():
            escaped = query.strip().lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            pat = f"%{escaped}%"
            where_parts.append(
                "("
                "LOWER(COALESCE(author, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(caption, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(tags_json, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(user_tags_json, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(suggested_collection, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(final_collection, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(url, '')) LIKE ? ESCAPE '\\'"
                ")"
            )
            params.extend([pat] * 7)

        where_sql = f"WHERE {' AND '.join(where_parts)}" if where_parts else ""
        select_cols = """
            id, url, platform, shortcode, author, caption, media_type, media_paths_json,
            tags_json, user_tags_json, ai_summary, suggested_collection, final_collection,
            confidence, fact_check_status, signals_mismatch, unavailable_layers_json,
            analysis_progress_json, status, last_error, created_at, updated_at, analyzed_at
        """
        with self.connect() as conn:
            total_row = conn.execute(f"SELECT COUNT(*) AS cnt FROM posts {where_sql}", params).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                f"SELECT {select_cols} FROM posts {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()

        items: list[dict[str, Any]] = []
        for row in rows:
            progress = normalize_analysis_progress(
                {
                    "status": row["status"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "analyzed_at": row["analyzed_at"],
                    "last_error": row["last_error"],
                    "unavailable_layers": _json_loads(row["unavailable_layers_json"], []),
                    "analysis_progress": _json_loads(row["analysis_progress_json"], {}),
                }
            )
            caption = row["caption"] or ""
            items.append(
                {
                    "id": row["id"],
                    "url": row["url"],
                    "platform": row["platform"],
                    "shortcode": row["shortcode"],
                    "author": row["author"],
                    "caption_excerpt": (caption[:180] + "...") if len(caption) > 180 else caption,
                    "media_type": row["media_type"],
                    "media_paths": _json_loads(row["media_paths_json"], []),
                    "tags": _json_loads(row["tags_json"], []),
                    "user_tags": _json_loads(row["user_tags_json"], []),
                    "ai_summary": row["ai_summary"],
                    "suggested_collection": row["suggested_collection"],
                    "final_collection": row["final_collection"],
                    "confidence": row["confidence"],
                    "fact_check_status": row["fact_check_status"],
                    "signals_mismatch": bool(row["signals_mismatch"]),
                    "unavailable_layers": _json_loads(row["unavailable_layers_json"], []),
                    "current_stage": progress.get("current_stage", "queued"),
                    "status": row["status"],
                    "last_error": row["last_error"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "analyzed_at": row["analyzed_at"],
                }
            )
        return items, total

    def list_jobs_paginated(
        self,
        *,
        status: str | None = None,
        limit: int = 30,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where_sql = ""
        params: list[Any] = []
        if status and status != "all":
            where_sql = "WHERE j.status = ?"
            params.append(status)

        with self.connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM analysis_jobs j {where_sql}",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                f"""
                SELECT j.*, p.url AS post_url, p.author AS post_author, p.media_type AS post_media_type,
                       p.status AS post_status, p.analysis_progress_json AS post_progress_json,
                       p.created_at AS post_created_at, p.updated_at AS post_updated_at
                FROM analysis_jobs j
                LEFT JOIN posts p ON j.post_id = p.id
                {where_sql}
                ORDER BY
                    CASE j.status
                        WHEN 'running' THEN 0
                        WHEN 'retry_wait' THEN 1
                        WHEN 'queued' THEN 2
                        WHEN 'failed' THEN 3
                        ELSE 4
                    END ASC,
                    j.updated_at DESC,
                    j.id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

        items: list[dict[str, Any]] = []
        for r in rows:
            prog = normalize_analysis_progress(
                {
                    "status": r["post_status"] or "pending_analysis",
                    "created_at": r["post_created_at"],
                    "updated_at": r["post_updated_at"],
                    "analysis_progress": _json_loads(r["post_progress_json"], {}),
                }
            )
            items.append(
                {
                    "id": r["id"],
                    "post_id": r["post_id"],
                    "post_url": r["post_url"],
                    "post_author": r["post_author"],
                    "post_media_type": r["post_media_type"],
                    "post_status": r["post_status"],
                    "current_stage": prog.get("current_stage", "queued"),
                    "job_type": r["job_type"],
                    "status": r["status"],
                    "attempts": r["attempts"],
                    "max_attempts": r["max_attempts"],
                    "next_run_at": r["next_run_at"],
                    "is_cooldown": bool(
                        r["status"] == "retry_wait"
                        and str(r["last_error"] or "").startswith(("RateLimitError:", "BudgetExceededError:"))
                    ),
                    "last_error": r["last_error"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
            )
        return items, total

    def list_recent_failures(self, limit: int = 5) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, url, author, media_type, status, last_error, updated_at
                FROM posts
                WHERE status = 'failed' OR last_error IS NOT NULL
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Usage / Budget Ledger ---
    def record_usage(
        self,
        provider: str,
        model: str,
        tokens_used: int = 0,
        requests_count: int = 1,
        action_type: str = "llm_call",
        post_id: str | None = None,
    ) -> None:
        now_dt = datetime.now(timezone.utc)
        month_key = now_dt.strftime("%Y-%m")
        day_key = now_dt.strftime("%Y-%m-%d")
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO usage_ledger (
                    month_key, day_key, provider, model, requests_count, tokens_used, action_type, post_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (month_key, day_key, provider, model, requests_count, tokens_used, action_type, post_id, now_dt.isoformat()),
            )

    def get_monthly_usage(self, month_key: str | None = None) -> dict[str, int]:
        if month_key is None:
            month_key = datetime.now(timezone.utc).strftime("%Y-%m")
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(requests_count), 0) AS reqs, COALESCE(SUM(tokens_used), 0) AS toks
                FROM usage_ledger
                WHERE month_key = ? AND action_type = 'llm_call'
                """,
                (month_key,),
            ).fetchone()
            return {"requests": int(row["reqs"]), "tokens": int(row["toks"])}

    def get_daily_moves_count(self, day_key: str | None = None) -> int:
        if day_key is None:
            day_key = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(requests_count), 0) AS moves
                FROM usage_ledger
                WHERE day_key = ? AND action_type = 'move_post'
                """,
                (day_key,),
            ).fetchone()
            return int(row["moves"])

    # --- Provider / Model Telemetry (Phase 2A Observability) ---
    def record_provider_event(
        self,
        *,
        provider: str,
        model_id: str,
        outcome: str,
        operation: str = "llm_call",
        post_id: str | None = None,
        duration_ms: int = 0,
        actual_tokens: int = 0,
        estimated_input_tokens: int = 0,
        error_category: str | None = None,
        http_status: int | None = None,
        retry_after_seconds: float | None = None,
        used_fallback: bool = False,
        sanitized_error: str | None = None,
    ) -> int:
        now = utc_now_iso()
        clean_err = (sanitized_error or "")[:300] or None
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO provider_call_events (
                    post_id, operation, provider, model_id, outcome,
                    duration_ms, actual_tokens, estimated_input_tokens,
                    error_category, http_status, retry_after_seconds,
                    used_fallback, sanitized_error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post_id,
                    operation or "llm_call",
                    provider,
                    model_id,
                    outcome,
                    max(0, int(duration_ms)),
                    max(0, int(actual_tokens)),
                    max(0, int(estimated_input_tokens)),
                    error_category,
                    http_status,
                    retry_after_seconds,
                    1 if used_fallback else 0,
                    clean_err,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_post_provider_events(self, post_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM provider_call_events
                WHERE post_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (post_id, limit),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["used_fallback"] = bool(d.get("used_fallback"))
                out.append(d)
            return out

    def summarize_post_llm_usage(self, post_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not post_ids:
            return {}
        placeholders = ",".join("?" for _ in post_ids)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT post_id, provider, model_id, outcome, actual_tokens, used_fallback
                FROM provider_call_events
                WHERE post_id IN ({placeholders})
                ORDER BY id ASC
                """,
                post_ids,
            ).fetchall()
        grouped: dict[str, dict[str, Any]] = {}
        for r in rows:
            pid = str(r["post_id"])
            entry = grouped.setdefault(
                pid,
                {
                    "providers": [],
                    "models": [],
                    "total_calls": 0,
                    "success_calls": 0,
                    "actual_tokens": 0,
                    "fallback_used": False,
                    "mode_label": "No LLM",
                },
            )
            entry["total_calls"] += 1
            if r["outcome"] == "success":
                entry["success_calls"] += 1
                if r["provider"] not in entry["providers"]:
                    entry["providers"].append(r["provider"])
                if r["model_id"] not in entry["models"]:
                    entry["models"].append(r["model_id"])
            entry["actual_tokens"] += int(r["actual_tokens"] or 0)
            if r["used_fallback"]:
                entry["fallback_used"] = True

        for entry in grouped.values():
            provs = entry["providers"]
            if not provs:
                entry["mode_label"] = "No successful LLM call" if entry["total_calls"] > 0 else "Pending / Not called"
            elif provs == ["mock"]:
                entry["mode_label"] = "Mock (offline)"
            elif "gemini" in provs and "ollama" in provs:
                entry["mode_label"] = "Gemini + Local Ollama"
            elif "gemini" in provs:
                entry["mode_label"] = "Gemini"
            elif "ollama" in provs:
                entry["mode_label"] = "Local Ollama"
            else:
                entry["mode_label"] = ", ".join(provs)
        return grouped

    def get_provider_observability(self, recent_limit: int = 20) -> dict[str, Any]:
        now_dt = datetime.now(timezone.utc)
        minute_ago_iso = (now_dt - timedelta(seconds=60)).isoformat()
        today_prefix = now_dt.strftime("%Y-%m-%d")
        month_prefix = now_dt.strftime("%Y-%m")

        with self.connect() as conn:
            per_model_rows = conn.execute(
                """
                SELECT
                    provider,
                    model_id,
                    COUNT(*) AS total_calls,
                    SUM(CASE WHEN outcome = 'success' THEN 1 ELSE 0 END) AS success_calls,
                    SUM(CASE WHEN outcome = 'failed' THEN 1 ELSE 0 END) AS failed_calls,
                    SUM(CASE WHEN outcome = 'rate_limited' THEN 1 ELSE 0 END) AS rate_limited_calls,
                    SUM(CASE WHEN outcome = 'deferred' THEN 1 ELSE 0 END) AS deferred_calls,
                    SUM(CASE WHEN used_fallback = 1 THEN 1 ELSE 0 END) AS fallback_calls,
                    COALESCE(SUM(actual_tokens), 0) AS actual_tokens,
                    COALESCE(SUM(estimated_input_tokens), 0) AS estimated_input_tokens
                FROM provider_call_events
                GROUP BY provider, model_id
                ORDER BY total_calls DESC, provider ASC, model_id ASC
                """
            ).fetchall()

            last_success_row = conn.execute(
                """
                SELECT id, post_id, operation, provider, model_id, duration_ms, actual_tokens, used_fallback, created_at
                FROM provider_call_events
                WHERE outcome = 'success'
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()

            latest_error_row = conn.execute(
                """
                SELECT id, post_id, operation, provider, model_id, outcome, error_category,
                       http_status, retry_after_seconds, sanitized_error, created_at
                FROM provider_call_events
                WHERE outcome IN ('rate_limited', 'deferred', 'failed', 'unavailable')
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()

            recent_rows = conn.execute(
                """
                SELECT id, post_id, operation, provider, model_id, outcome, duration_ms,
                       actual_tokens, estimated_input_tokens, error_category, http_status,
                       retry_after_seconds, used_fallback, sanitized_error, created_at
                FROM provider_call_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (recent_limit,),
            ).fetchall()

            def _window_stats(where_sql: str, param: str) -> dict[str, Any]:
                w_rows = conn.execute(
                    f"""
                    SELECT
                        provider,
                        COUNT(*) AS calls,
                        SUM(CASE WHEN outcome = 'success' THEN 1 ELSE 0 END) AS success_calls,
                        COALESCE(SUM(actual_tokens), 0) AS actual_tokens,
                        COALESCE(SUM(estimated_input_tokens), 0) AS estimated_input_tokens
                    FROM provider_call_events
                    WHERE {where_sql}
                    GROUP BY provider
                    """,
                    (param,),
                ).fetchall()
                by_provider: dict[str, dict[str, int]] = {}
                total_calls = 0
                total_tokens = 0
                for wr in w_rows:
                    p = wr["provider"]
                    calls = int(wr["calls"] or 0)
                    succ = int(wr["success_calls"] or 0)
                    toks = int(wr["actual_tokens"] or 0)
                    est = int(wr["estimated_input_tokens"] or 0)
                    by_provider[p] = {
                        "calls": calls,
                        "success_calls": succ,
                        "actual_tokens": toks,
                        "estimated_input_tokens": est,
                    }
                    total_calls += calls
                    total_tokens += toks
                return {
                    "total_calls": total_calls,
                    "actual_tokens": total_tokens,
                    "by_provider": by_provider,
                }

            windows = {
                "last_minute": _window_stats("created_at >= ?", minute_ago_iso),
                "today_utc": _window_stats("created_at LIKE ?", f"{today_prefix}%"),
                "current_month": _window_stats("created_at LIKE ?", f"{month_prefix}%"),
            }

            cooldown_rows = conn.execute(
                """
                SELECT j.id, j.post_id, j.job_type, j.attempts, j.max_attempts, j.next_run_at, j.last_error, p.platform, p.author
                FROM analysis_jobs j
                LEFT JOIN posts p ON p.id = j.post_id
                WHERE j.status = 'retry_wait'
                  AND (
                    j.last_error LIKE 'RateLimitError:%'
                    OR j.last_error LIKE 'BudgetExceededError:%'
                  )
                ORDER BY j.next_run_at ASC
                LIMIT 10
                """
            ).fetchall()

        per_model = [
            {
                "provider": r["provider"],
                "model_id": r["model_id"],
                "total_calls": int(r["total_calls"] or 0),
                "success_calls": int(r["success_calls"] or 0),
                "failed_calls": int(r["failed_calls"] or 0),
                "rate_limited_calls": int(r["rate_limited_calls"] or 0),
                "deferred_calls": int(r["deferred_calls"] or 0),
                "fallback_calls": int(r["fallback_calls"] or 0),
                "actual_tokens": int(r["actual_tokens"] or 0),
                "estimated_input_tokens": int(r["estimated_input_tokens"] or 0),
            }
            for r in per_model_rows
        ]

        latest_err = dict(latest_error_row) if latest_error_row else None
        if latest_err and latest_err.get("retry_after_seconds") is not None:
            try:
                created_dt = datetime.fromisoformat(latest_err["created_at"])
                latest_err["cooldown_until"] = (
                    created_dt + timedelta(seconds=float(latest_err["retry_after_seconds"]))
                ).isoformat()
            except ValueError:
                latest_err["cooldown_until"] = None
        elif latest_err:
            latest_err["cooldown_until"] = None

        last_succ = dict(last_success_row) if last_success_row else None
        if last_succ:
            last_succ["used_fallback"] = bool(last_succ.get("used_fallback"))

        recent_events = []
        for r in recent_rows:
            ev = dict(r)
            ev["used_fallback"] = bool(ev.get("used_fallback"))
            recent_events.append(ev)

        active_cooldowns = [
            {
                "job_id": int(r["id"]),
                "post_id": r["post_id"],
                "platform": r["platform"] or "unknown",
                "author": r["author"],
                "job_type": r["job_type"],
                "attempts": int(r["attempts"]),
                "max_attempts": int(r["max_attempts"]),
                "next_run_at": r["next_run_at"],
                "reason": r["last_error"],
            }
            for r in cooldown_rows
        ]

        return {
            "per_provider_model": per_model,
            "observed_windows": windows,
            "last_success": last_succ,
            "latest_error": latest_err,
            "active_cooldowns": active_cooldowns,
            "recent_events": recent_events,
        }

    # --- Dashboard Bootstrap & Session Auth ---
    def create_dashboard_bootstrap_token(
        self,
        *,
        token_hash: str,
        origin: str,
        expires_at: str,
    ) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM dashboard_bootstrap_tokens WHERE expires_at <= ? OR used_at IS NOT NULL",
                (now,),
            )
            conn.execute(
                """
                INSERT INTO dashboard_bootstrap_tokens (token_hash, origin, expires_at, used_at, created_at)
                VALUES (?, ?, ?, NULL, ?)
                """,
                (token_hash, origin, expires_at, now),
            )

    def consume_dashboard_bootstrap_token(self, token_hash: str) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.connect() as conn:
            row = conn.execute(
                """
                UPDATE dashboard_bootstrap_tokens
                SET used_at = ?
                WHERE token_hash = ? AND used_at IS NULL AND expires_at > ?
                RETURNING token_hash, origin, expires_at, created_at
                """,
                (now, token_hash, now),
            ).fetchone()
            return dict(row) if row else None

    def create_dashboard_session(
        self,
        *,
        session_hash: str,
        csrf_token: str,
        origin: str,
        expires_at: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM dashboard_sessions WHERE expires_at <= ? OR revoked_at IS NOT NULL",
                (now,),
            )
            conn.execute(
                """
                INSERT INTO dashboard_sessions (session_hash, csrf_token, origin, expires_at, revoked_at, created_at)
                VALUES (?, ?, ?, ?, NULL, ?)
                """,
                (session_hash, csrf_token, origin, expires_at, now),
            )
        return {
            "csrf_token": csrf_token,
            "origin": origin,
            "expires_at": expires_at,
            "created_at": now,
        }

    def get_dashboard_session(self, session_hash: str) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT session_hash, csrf_token, origin, expires_at, revoked_at, created_at
                FROM dashboard_sessions
                WHERE session_hash = ? AND revoked_at IS NULL AND expires_at > ?
                """,
                (session_hash, now),
            ).fetchone()
            return dict(row) if row else None

    def revoke_dashboard_session(self, session_hash: str) -> bool:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE dashboard_sessions SET revoked_at = ? WHERE session_hash = ? AND revoked_at IS NULL",
                (now, session_hash),
            )
            return cur.rowcount > 0
