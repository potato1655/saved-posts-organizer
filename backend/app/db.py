"""SQLite database initialization, schema, and data-access helpers."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
from typing import Any, Iterator, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from app.models import PostCaptureRequest, normalize_completeness_flag
from app.pipeline.progress import build_initial_progress, normalize_analysis_progress
from app.privacy import (
    _PRIVATE_POST_TAGS,
    _SENSITIVE_MEDIA_TAGS,
    DependencyPrivacyRevokedError,
    OutboundPrivacyPolicy,
    PrivacyRevokedMidRunError,
    _is_similar_post_restricted_for_cloud,
    classify_post_privacy,
    extract_tag_privacy_flags,
    merge_capture_privacy_and_raw_captured,
    normalize_privacy_tag,
    strip_privacy_flags_for_explicit_relaxation,
)


class StaleLeaseError(RuntimeError):
    """Raised when a worker attempts a state or result write after losing lease ownership."""


class AnalysisOwnershipConflictError(RuntimeError):
    """Raised when an analysis entry point conflicts with an active per-post execution lease."""

    def __init__(
        self,
        post_id: str,
        *,
        job_id: int | None = None,
        owner: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.post_id = post_id
        self.job_id = job_id
        self.owner = owner
        super().__init__(
            detail
            or f"Post {post_id} already has an active running analysis job (job_id={job_id}, owner={owner or 'unknown'})."
        )


@dataclass(frozen=True)
class JobLeaseContext:
    job_id: int
    post_id: str
    worker_id: str
    claim_token: str
    claim_generation: int
    created_for_direct_run: bool = False


EPHEMERAL_CDN_QUERY_PARAMS = frozenset(
    {
        "oh",
        "oe",
        "_nc_ht",
        "_nc_cat",
        "_nc_ohc",
        "_nc_gid",
        "_nc_sid",
        "_nc_ad",
        "_nc_eui2",
        "ccb",
        "efg",
        "edm",
        "ig_cache_key",
        "igsh",
        "igshid",
        "__a",
        "dl",
        "stp",
    }
)


def normalize_media_identity_url(raw_url: str) -> str:
    """Normalizes CDN URLs by removing ephemeral signature/tracking query params while keeping functional params."""
    text = (raw_url or "").strip()
    if not text:
        return ""
    try:
        parts = urlsplit(text)
    except ValueError:
        return text
    if not parts.scheme or not parts.netloc:
        return text
    kept = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in EPHEMERAL_CDN_QUERY_PARAMS
    ]
    kept.sort(key=lambda pair: (pair[0], pair[1]))
    clean_query = urlencode(kept, doseq=True)
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, clean_query, ""))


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
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000;")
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

                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS worker_control_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    analysis_paused INTEGER NOT NULL DEFAULT 0,
                    pause_reason TEXT,
                    paused_at TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS provider_suspensions (
                    provider TEXT NOT NULL,
                    scope TEXT NOT NULL DEFAULT 'provider',
                    model TEXT NOT NULL DEFAULT '',
                    error_category TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    retry_after_seconds REAL,
                    suspended_until TEXT,
                    requires_manual_action INTEGER NOT NULL DEFAULT 0,
                    suspended_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (provider, scope, model)
                );

                CREATE TABLE IF NOT EXISTS analysis_stage_checkpoints (
                    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    stage_key TEXT NOT NULL,
                    input_fingerprint TEXT NOT NULL,
                    config_fingerprint TEXT NOT NULL,
                    algorithm_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    artifact_refs_json TEXT NOT NULL DEFAULT '[]',
                    provider TEXT,
                    model TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (post_id, stage_key)
                );

                CREATE INDEX IF NOT EXISTS idx_checkpoints_post ON analysis_stage_checkpoints(post_id);

                CREATE TABLE IF NOT EXISTS media_assets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
                    asset_index INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    canonical_url_hash TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    mime_type TEXT,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    local_path TEXT NOT NULL,
                    validated INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (post_id, asset_index, sha256)
                );

                CREATE INDEX IF NOT EXISTS idx_media_assets_post ON media_assets(post_id, asset_index);

                CREATE TABLE IF NOT EXISTS model_catalog (
                    model_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    provider TEXT NOT NULL DEFAULT 'gemini',
                    supports_text INTEGER NOT NULL DEFAULT 1,
                    supports_vision INTEGER NOT NULL DEFAULT 0,
                    supports_structured_json INTEGER NOT NULL DEFAULT 1,
                    supported_operations_json TEXT NOT NULL DEFAULT '[]',
                    context_token_limit INTEGER,
                    output_token_limit INTEGER,
                    free_tier_eligible INTEGER NOT NULL DEFAULT 0,
                    is_paid_only INTEGER NOT NULL DEFAULT 0,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    verified INTEGER NOT NULL DEFAULT 0,
                    quota_pool_id TEXT NOT NULL DEFAULT 'gemini:default_project_pool',
                    rpm_limit INTEGER,
                    tpm_limit INTEGER,
                    rpd_limit INTEGER,
                    priority_tier INTEGER NOT NULL DEFAULT 100,
                    config_source TEXT NOT NULL DEFAULT 'builtin_conservative',
                    verified_at TEXT,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS quota_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE,
                    provider TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    quota_pool_id TEXT NOT NULL,
                    project_scope TEXT NOT NULL DEFAULT 'default',
                    operation TEXT NOT NULL DEFAULT 'llm_call',
                    post_id TEXT,
                    job_id INTEGER,
                    claim_token TEXT,
                    claim_generation INTEGER,
                    state TEXT NOT NULL,
                    requests_reserved INTEGER NOT NULL DEFAULT 1,
                    estimated_input_tokens INTEGER NOT NULL DEFAULT 0,
                    reserved_output_token_allowance INTEGER NOT NULL DEFAULT 0,
                    actual_input_tokens INTEGER,
                    actual_output_tokens INTEGER,
                    actual_total_tokens INTEGER,
                    quota_day_key TEXT NOT NULL,
                    month_key TEXT NOT NULL,
                    counted_against_quota INTEGER NOT NULL DEFAULT 1,
                    usage_ledger_recorded INTEGER NOT NULL DEFAULT 0,
                    provider_event_recorded INTEGER NOT NULL DEFAULT 0,
                    bound_post_id TEXT,
                    bound_provider TEXT NOT NULL DEFAULT '',
                    bound_quota_pool_id TEXT NOT NULL DEFAULT '',
                    bound_operation TEXT NOT NULL DEFAULT 'llm_call',
                    bound_model_id TEXT NOT NULL DEFAULT '',
                    bound_requires_vision INTEGER NOT NULL DEFAULT 0,
                    bound_requires_json INTEGER NOT NULL DEFAULT 0,
                    bound_allow_unknown_limits INTEGER NOT NULL DEFAULT 0,
                    bound_expected_privacy_revision INTEGER,
                    bound_expected_evidence_revision INTEGER,
                    bound_similar_post_ids_json TEXT NOT NULL DEFAULT '[]',
                    bound_similar_dependencies_json TEXT NOT NULL DEFAULT '[]',
                    bound_require_post_record INTEGER NOT NULL DEFAULT 0,
                    bound_job_id INTEGER,
                    bound_claim_token TEXT,
                    bound_claim_generation INTEGER,
                    bound_context_hash TEXT NOT NULL DEFAULT '',
                    error_category TEXT,
                    http_status INTEGER,
                    retry_after_seconds REAL,
                    reserved_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    dispatched_at TEXT,
                    settled_at TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_qres_state_expires ON quota_reservations(state, expires_at);
                CREATE INDEX IF NOT EXISTS idx_qres_pool_day ON quota_reservations(quota_pool_id, quota_day_key, state);
                CREATE INDEX IF NOT EXISTS idx_qres_project_day ON quota_reservations(project_scope, quota_day_key, state);
                CREATE INDEX IF NOT EXISTS idx_qres_provider_model_time ON quota_reservations(provider, model_id, reserved_at);
                CREATE INDEX IF NOT EXISTS idx_qres_month_state ON quota_reservations(month_key, state);

                CREATE TABLE IF NOT EXISTS quota_pools (
                    quota_pool_id TEXT PRIMARY KEY,
                    provider TEXT NOT NULL DEFAULT 'gemini',
                    project_scope TEXT NOT NULL DEFAULT 'default',
                    rpm_limit INTEGER,
                    tpm_limit INTEGER,
                    rpd_limit INTEGER,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS quota_cooldowns (
                    scope TEXT NOT NULL,
                    target_key TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    error_category TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    retry_after_seconds REAL,
                    cooldown_until TEXT,
                    requires_manual_action INTEGER NOT NULL DEFAULT 0,
                    quota_scope_unknown INTEGER NOT NULL DEFAULT 0,
                    quota_metric TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (scope, target_key)
                );

                CREATE INDEX IF NOT EXISTS idx_qcooldown_provider ON quota_cooldowns(provider, cooldown_until);
                """
            )
            self._run_migrations(conn)

    @staticmethod
    def _ensure_table_columns(
        conn: sqlite3.Connection,
        table_name: str,
        columns: list[tuple[str, str]],
    ) -> None:
        existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}
        for col_name, col_def in columns:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")
                existing.add(col_name)

    def _run_migrations(self, conn: sqlite3.Connection) -> None:
        now = utc_now_iso()
        # Migration 1: Phase 2A post columns
        self._ensure_table_columns(
            conn,
            "posts",
            [
                ("unavailable_layers_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("analysis_progress_json", "TEXT NOT NULL DEFAULT '{}'"),
            ],
        )
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (1, ?, ?)",
            ("phase2a_post_columns", now),
        )

        # Migration 2: Phase 2B.1 durable controls, leases, checkpoints, provenance & media assets
        self._ensure_table_columns(
            conn,
            "posts",
            [
                ("platform_post_id", "TEXT"),
                ("previous_analysis_json", "TEXT"),
                ("reanalysis_in_progress", "INTEGER NOT NULL DEFAULT 0"),
                ("reanalysis_last_error", "TEXT"),
                ("edit_revision", "INTEGER NOT NULL DEFAULT 0"),
            ],
        )
        conn.execute(
            """
            UPDATE posts
            SET platform_post_id = TRIM(shortcode)
            WHERE (platform_post_id IS NULL OR TRIM(platform_post_id) = '')
              AND shortcode IS NOT NULL
              AND TRIM(shortcode) != ''
            """
        )

        dup_post_ids = conn.execute(
            """
            SELECT platform, platform_post_id
            FROM posts
            WHERE platform_post_id IS NOT NULL AND TRIM(platform_post_id) != ''
            GROUP BY platform, platform_post_id
            HAVING COUNT(*) > 1
            LIMIT 1
            """
        ).fetchone()
        if dup_post_ids is None:
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_posts_platform_post_id
                ON posts(platform, platform_post_id)
                WHERE platform_post_id IS NOT NULL AND TRIM(platform_post_id) != ''
                """
            )
        else:
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_posts_platform_post_id_nonuniq ON posts(platform, platform_post_id)"
            )

        self._ensure_table_columns(
            conn,
            "analysis_jobs",
            [
                ("worker_id", "TEXT"),
                ("lease_expires_at", "TEXT"),
                ("heartbeat_at", "TEXT"),
                ("deferrals_count", "INTEGER NOT NULL DEFAULT 0"),
                ("deferred_reason", "TEXT"),
                ("last_error_category", "TEXT"),
            ],
        )

        dup_active_jobs = conn.execute(
            """
            SELECT post_id
            FROM analysis_jobs
            WHERE status IN ('queued', 'retry_wait', 'running')
            GROUP BY post_id
            HAVING COUNT(*) > 1
            LIMIT 1
            """
        ).fetchone()
        if dup_active_jobs is None:
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_one_active_per_post
                ON analysis_jobs(post_id)
                WHERE status IN ('queued', 'retry_wait', 'running')
                """
            )

        conn.execute(
            """
            INSERT OR IGNORE INTO worker_control_state (id, analysis_paused, pause_reason, paused_at, updated_at)
            VALUES (1, 0, NULL, NULL, ?)
            """,
            (now,),
        )
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (2, ?, ?)",
            ("phase2b1_controls_leases_checkpoints", now),
        )

        # Migration 3: Phase 2B.1.1 durable ownership fencing on analysis_jobs
        self._ensure_table_columns(
            conn,
            "analysis_jobs",
            [
                ("claim_token", "TEXT"),
                ("claim_generation", "INTEGER NOT NULL DEFAULT 0"),
            ],
        )
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (3, ?, ?)",
            ("phase2b1_ownership_fencing", now),
        )

        # Migration 4: Phase 2B.1.3 evidence revisions, stale tracking, and follow-up refresh flags
        mig4_done = conn.execute("SELECT 1 FROM schema_migrations WHERE version = 4").fetchone() is not None
        self._ensure_table_columns(
            conn,
            "posts",
            [
                ("evidence_revision", "INTEGER NOT NULL DEFAULT 1"),
                ("analysis_evidence_revision", "INTEGER NOT NULL DEFAULT 0"),
                ("analysis_stale", "INTEGER NOT NULL DEFAULT 0"),
            ],
        )
        self._ensure_table_columns(
            conn,
            "analysis_jobs",
            [
                ("followup_requested", "INTEGER NOT NULL DEFAULT 0"),
            ],
        )
        if not mig4_done:
            conn.execute(
                """
                UPDATE posts
                SET analysis_evidence_revision = COALESCE(evidence_revision, 1),
                    analysis_stale = 0
                WHERE COALESCE(analysis_evidence_revision, 0) = 0
                  AND COALESCE(reanalysis_in_progress, 0) = 0
                  AND (status IN ('analyzed', 'needs_review') OR (ai_summary IS NOT NULL AND analyzed_at IS NOT NULL))
                """
            )
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (4, ?, ?)",
            ("phase2b1_evidence_revisions", now),
        )

        # Migration 5: Phase 2B.2.0B durable privacy state & privacy revisions
        mig5_done = conn.execute("SELECT 1 FROM schema_migrations WHERE version = 5").fetchone() is not None
        self._ensure_table_columns(
            conn,
            "posts",
            [
                ("privacy_is_private", "INTEGER NOT NULL DEFAULT 0"),
                ("privacy_sensitive_media", "INTEGER NOT NULL DEFAULT 0"),
                ("privacy_source", "TEXT NOT NULL DEFAULT 'default'"),
                ("privacy_revision", "INTEGER NOT NULL DEFAULT 1"),
                ("analysis_privacy_revision", "INTEGER NOT NULL DEFAULT 0"),
            ],
        )
        if not mig5_done:
            legacy_rows = conn.execute(
                """
                SELECT id, raw_captured_json, hashtags_json, user_tags_json, unavailable_layers_json,
                       status, ai_summary, analyzed_at, COALESCE(analysis_evidence_revision, 0) AS analysis_evidence_revision,
                       COALESCE(privacy_revision, 1) AS privacy_revision
                FROM posts
                """
            ).fetchall()
            for r in legacy_rows:
                cand_post = {
                    "raw_captured": _json_loads(r["raw_captured_json"], {}),
                    "hashtags": _json_loads(r["hashtags_json"], []),
                    "user_tags": _json_loads(r["user_tags_json"], []),
                }
                priv_cls = classify_post_privacy(cand_post)
                p_priv = 1 if priv_cls.private_post_restricted else 0
                p_sens = 1 if priv_cls.sensitive_media_restricted else 0
                p_src = "capture" if (p_priv or p_sens) else "default"
                has_done_analysis = (
                    r["status"] in ("analyzed", "needs_review")
                    or (bool(r["ai_summary"]) and bool(r["analyzed_at"]))
                    or int(r["analysis_evidence_revision"] or 0) > 0
                )
                a_priv_rev = int(r["privacy_revision"] or 1) if has_done_analysis else 0
                conn.execute(
                    """
                    UPDATE posts
                    SET privacy_is_private = MAX(COALESCE(privacy_is_private, 0), ?),
                        privacy_sensitive_media = MAX(COALESCE(privacy_sensitive_media, 0), ?),
                        privacy_source = CASE WHEN (? = 1 OR ? = 1) AND COALESCE(privacy_source, 'default') = 'default' THEN ? ELSE COALESCE(privacy_source, 'default') END,
                        analysis_privacy_revision = CASE WHEN COALESCE(analysis_privacy_revision, 0) = 0 THEN ? ELSE analysis_privacy_revision END
                    WHERE id = ?
                    """,
                    (p_priv, p_sens, p_priv, p_sens, p_src, a_priv_rev, r["id"]),
                )
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (5, ?, ?)",
            ("phase2b2_durable_privacy", now),
        )

        # Migration 6: Phase 2B.2.1 offline model catalog, transactional quota reservations, and cooldowns
        self._ensure_table_columns(
            conn,
            "provider_suspensions",
            [
                ("quota_metric", "TEXT"),
            ],
        )
        from app.providers.model_catalog import BUILTIN_GEMINI_MODEL_CATALOG

        for entry in BUILTIN_GEMINI_MODEL_CATALOG:
            conn.execute(
                """
                INSERT OR IGNORE INTO model_catalog (
                    model_id, display_name, provider, supports_text, supports_vision,
                    supports_structured_json, supported_operations_json,
                    context_token_limit, output_token_limit, free_tier_eligible,
                    is_paid_only, enabled, verified, quota_pool_id,
                    rpm_limit, tpm_limit, rpd_limit, priority_tier,
                    config_source, verified_at, notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.model_id,
                    entry.display_name,
                    entry.provider,
                    1 if entry.supports_text else 0,
                    1 if entry.supports_vision else 0,
                    1 if entry.supports_structured_json else 0,
                    _json_dumps(list(entry.supported_operations)),
                    entry.context_token_limit,
                    entry.output_token_limit,
                    1 if entry.free_tier_eligible else 0,
                    1 if entry.is_paid_only else 0,
                    1 if entry.enabled else 0,
                    1 if entry.verified else 0,
                    entry.quota_pool_id,
                    entry.rpm_limit,
                    entry.tpm_limit,
                    entry.rpd_limit,
                    entry.priority_tier,
                    entry.config_source,
                    entry.verified_at,
                    entry.notes,
                    now,
                    now,
                ),
            )
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (6, ?, ?)",
            ("phase2b2_model_catalog_and_quota_ledger", now),
        )

        # Migration 7: Phase 2B.2.1A bound reservation authorization, output token allowance,
        # project/pool limits, and non-fabricated catalog defaults (preserving user overrides).
        mig7_done = conn.execute("SELECT 1 FROM schema_migrations WHERE version = 7").fetchone() is not None
        self._ensure_table_columns(
            conn,
            "quota_reservations",
            [
                ("reserved_output_token_allowance", "INTEGER NOT NULL DEFAULT 0"),
                ("bound_post_id", "TEXT"),
                ("bound_operation", "TEXT NOT NULL DEFAULT 'llm_call'"),
                ("bound_model_id", "TEXT NOT NULL DEFAULT ''"),
                ("bound_expected_privacy_revision", "INTEGER"),
                ("bound_expected_evidence_revision", "INTEGER"),
                ("bound_similar_post_ids_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("bound_similar_dependencies_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("bound_require_post_record", "INTEGER NOT NULL DEFAULT 0"),
                ("bound_job_id", "INTEGER"),
                ("bound_claim_token", "TEXT"),
                ("bound_claim_generation", "INTEGER"),
            ],
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_qres_project_day ON quota_reservations(project_scope, quota_day_key, state)"
        )
        if not mig7_done:
            # Backfill legacy Migration 6 reservation rows safely
            conn.execute(
                """
                UPDATE quota_reservations
                SET bound_post_id = COALESCE(bound_post_id, post_id),
                    bound_operation = CASE
                        WHEN TRIM(COALESCE(bound_operation, '')) = '' OR bound_operation = 'llm_call' THEN operation
                        ELSE bound_operation
                    END,
                    bound_model_id = CASE WHEN TRIM(COALESCE(bound_model_id, '')) = '' THEN model_id ELSE bound_model_id END,
                    bound_job_id = COALESCE(bound_job_id, job_id),
                    bound_claim_token = COALESCE(bound_claim_token, claim_token),
                    bound_claim_generation = COALESCE(bound_claim_generation, claim_generation)
                """
            )
            # Clear Phase 2B.2.1 fabricated builtin verification defaults regardless of custom limits,
            # while strictly preserving customized quota limits and explicit user verification.
            conn.execute(
                """
                UPDATE model_catalog
                SET verified = 0,
                    free_tier_eligible = 0,
                    verified_at = NULL,
                    config_source = 'builtin_metadata',
                    notes = 'Known model metadata only; requires explicit project verification and quota limits before automatic selection.'
                WHERE config_source = 'builtin_catalog'
                  AND (verified_at = '2026-12-19T00:00:00+00:00' OR verified_at IS NULL)
                """
            )
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (7, ?, ?)",
            ("phase2b2_quota_hardening_v2", now),
        )

        # Migration 8: Phase 2B.2.1B canonical immutable reservation context,
        # legacy Migration 6/7 backfill fixes, safe cancellation of incomplete legacy
        # undispatched reservations, and complete removal of fabricated builtin verification.
        mig8_done = conn.execute("SELECT 1 FROM schema_migrations WHERE version = 8").fetchone() is not None
        self._ensure_table_columns(
            conn,
            "quota_reservations",
            [
                ("bound_provider", "TEXT NOT NULL DEFAULT ''"),
                ("bound_quota_pool_id", "TEXT NOT NULL DEFAULT ''"),
                ("bound_requires_vision", "INTEGER NOT NULL DEFAULT 0"),
                ("bound_requires_json", "INTEGER NOT NULL DEFAULT 0"),
                ("bound_allow_unknown_limits", "INTEGER NOT NULL DEFAULT 0"),
                ("bound_context_hash", "TEXT NOT NULL DEFAULT ''"),
            ],
        )
        if not mig8_done:
            conn.execute(
                """
                UPDATE quota_reservations
                SET bound_provider = CASE WHEN TRIM(COALESCE(bound_provider, '')) = '' THEN provider ELSE bound_provider END,
                    bound_quota_pool_id = CASE WHEN TRIM(COALESCE(bound_quota_pool_id, '')) = '' THEN quota_pool_id ELSE bound_quota_pool_id END,
                    bound_model_id = CASE WHEN TRIM(COALESCE(bound_model_id, '')) = '' THEN model_id ELSE bound_model_id END,
                    bound_operation = CASE
                        WHEN TRIM(COALESCE(bound_operation, '')) = '' OR bound_operation = 'llm_call' THEN operation
                        ELSE bound_operation
                    END,
                    bound_post_id = COALESCE(bound_post_id, post_id),
                    bound_job_id = COALESCE(bound_job_id, job_id),
                    bound_claim_token = COALESCE(bound_claim_token, claim_token),
                    bound_claim_generation = COALESCE(bound_claim_generation, claim_generation),
                    bound_require_post_record = CASE
                        WHEN post_id IS NOT NULL THEN 1
                        ELSE COALESCE(bound_require_post_record, 0)
                    END
                WHERE TRIM(COALESCE(bound_context_hash, '')) = ''
                """
            )
            # Safely cancel legacy undispatched reservations lacking complete bound authorization context
            # while leaving dispatched, unknown_outcome, settled, failed, and cancelled rows untouched.
            conn.execute(
                """
                UPDATE quota_reservations
                SET state = 'cancelled',
                    counted_against_quota = 0,
                    error_category = 'legacy_reservation_cancelled_missing_context',
                    settled_at = COALESCE(settled_at, ?),
                    updated_at = ?
                WHERE state = 'reserved'
                  AND (
                      TRIM(COALESCE(bound_context_hash, '')) = ''
                      OR TRIM(COALESCE(bound_provider, '')) = ''
                      OR TRIM(COALESCE(bound_quota_pool_id, '')) = ''
                      OR TRIM(COALESCE(bound_model_id, '')) = ''
                      OR TRIM(COALESCE(bound_operation, '')) = ''
                      OR (
                          (bound_post_id IS NOT NULL OR COALESCE(bound_require_post_record, 0) = 1)
                          AND (bound_expected_privacy_revision IS NULL OR bound_expected_evidence_revision IS NULL)
                      )
                  )
                """,
                (now, now),
            )
            # Ensure fabricated builtin_catalog verification is removed even when rpm/tpm/rpd were customized,
            # while preserving all user-configured quota limits and explicit user verifications.
            conn.execute(
                """
                UPDATE model_catalog
                SET verified = 0,
                    free_tier_eligible = 0,
                    verified_at = NULL,
                    config_source = 'builtin_metadata',
                    notes = 'Known model metadata only; requires explicit project verification and quota limits before automatic selection.'
                WHERE config_source = 'builtin_catalog'
                  AND (verified_at = '2026-12-19T00:00:00+00:00' OR verified_at IS NULL)
                """
            )
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (8, ?, ?)",
            ("phase2b2_reservation_context_and_legacy_fixes", now),
        )

        # Migration 9: Phase 2B.2.2B usage provenance persistence across reservations,
        # usage_ledger, and provider_call_events. Historical records default honestly to 'unknown'.
        self._ensure_table_columns(
            conn,
            "quota_reservations",
            [("usage_provenance", "TEXT NOT NULL DEFAULT 'unknown'")],
        )
        self._ensure_table_columns(
            conn,
            "usage_ledger",
            [("usage_provenance", "TEXT NOT NULL DEFAULT 'unknown'")],
        )
        self._ensure_table_columns(
            conn,
            "provider_call_events",
            [("usage_provenance", "TEXT NOT NULL DEFAULT 'unknown'")],
        )
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) VALUES (9, ?, ?)",
            ("phase2b2_usage_provenance", now),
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

        row_keys = set(row.keys())
        post_dict = {
            "id": post_id,
            "url": row["url"],
            "platform": row["platform"],
            "shortcode": row["shortcode"],
            "platform_post_id": row["platform_post_id"] if "platform_post_id" in row_keys else row["shortcode"],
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
            "reanalysis_in_progress": bool(row["reanalysis_in_progress"]) if "reanalysis_in_progress" in row_keys else False,
            "reanalysis_last_error": row["reanalysis_last_error"] if "reanalysis_last_error" in row_keys else None,
            "previous_analysis": _json_loads(row["previous_analysis_json"], None) if "previous_analysis_json" in row_keys else None,
            "edit_revision": int(row["edit_revision"] or 0) if "edit_revision" in row_keys else 0,
            "evidence_revision": int(row["evidence_revision"] or 1) if "evidence_revision" in row_keys else 1,
            "analysis_evidence_revision": int(row["analysis_evidence_revision"] or 0) if "analysis_evidence_revision" in row_keys else 0,
            "analysis_stale": bool(row["analysis_stale"]) if "analysis_stale" in row_keys else False,
            "privacy_is_private": bool(row["privacy_is_private"]) if "privacy_is_private" in row_keys else False,
            "privacy_sensitive_media": bool(row["privacy_sensitive_media"]) if "privacy_sensitive_media" in row_keys else False,
            "privacy_source": str(row["privacy_source"] or "default") if "privacy_source" in row_keys else "default",
            "privacy_revision": int(row["privacy_revision"] or 1) if "privacy_revision" in row_keys else 1,
            "analysis_privacy_revision": int(row["analysis_privacy_revision"] or 0) if "analysis_privacy_revision" in row_keys else 0,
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

    @staticmethod
    def _capture_source_rank(source: str | None) -> int:
        ranks = {
            "fixture": 3,
            "manual": 3,
            "reanalyze": 3,
            "detail": 3,
            "save_click": 2,
            "saved_tab": 1,
        }
        return ranks.get(str(source or "saved_tab").lower(), 1)

    @staticmethod
    def _is_caption_truncated(text: str) -> bool:
        stripped = (text or "").strip()
        return stripped.endswith("...") or stripped.endswith("…")

    @staticmethod
    def _media_item_url(item: Any) -> str:
        if isinstance(item, str):
            return item.strip()
        if isinstance(item, dict):
            return str(item.get("url") or "").strip()
        return ""

    @staticmethod
    def _media_item_kind(item: Any) -> str:
        if isinstance(item, dict):
            return str(item.get("kind") or "unknown").lower()
        return "unknown"

    @classmethod
    def _media_identity_key(cls, item: Any) -> str:
        url = cls._media_item_url(item)
        if not url:
            return ""
        return normalize_media_identity_url(url)

    @classmethod
    def _dedupe_media_items(cls, items: list[Any]) -> list[Any]:
        seen: set[str] = set()
        out: list[Any] = []
        for item in items:
            key = cls._media_identity_key(item)
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(item)
        return out

    @classmethod
    def _prefer_higher_fidelity_item(cls, base_item: Any, incoming_item: Any, *, preserve_index: bool = True) -> Any:
        if incoming_item is None:
            return base_item
        old_kind = cls._media_item_kind(base_item)
        new_kind = cls._media_item_kind(incoming_item)
        # Never downgrade higher-fidelity video to image/unknown
        if old_kind == "video" and new_kind != "video":
            return base_item
        if isinstance(base_item, dict) and isinstance(incoming_item, dict):
            merged_item = dict(base_item)
            merged_item["url"] = cls._media_item_url(incoming_item) or merged_item.get("url", "")
            if new_kind != "unknown":
                merged_item["kind"] = new_kind
            if preserve_index:
                if "index" in base_item:
                    merged_item["index"] = base_item["index"]
            else:
                merged_item.pop("index", None)
            return merged_item
        if isinstance(incoming_item, dict):
            res = dict(incoming_item)
            if not preserve_index:
                res.pop("index", None)
            return res
        return incoming_item

    @classmethod
    def _refresh_signed_urls(cls, base_items: list[Any], incoming_items: list[Any]) -> list[Any]:
        incoming_by_key = {
            cls._media_identity_key(it): it
            for it in incoming_items
            if cls._media_identity_key(it)
        }
        refreshed: list[Any] = []
        for idx, item in enumerate(base_items):
            key = cls._media_identity_key(item)
            inc = incoming_by_key.get(key)
            if inc is not None:
                merged_item = cls._prefer_higher_fidelity_item(item, inc, preserve_index=True)
                if isinstance(merged_item, dict) and "index" not in merged_item:
                    merged_item["index"] = idx
                refreshed.append(merged_item)
            else:
                refreshed.append(item)
        return refreshed

    @staticmethod
    def resolve_capture_completeness(
        payload: PostCaptureRequest,
        raw_captured: dict[str, Any] | None = None,
    ) -> dict[str, bool | None]:
        """
        Resolves strict completeness signals across whole-post, media, caption, and comments.
        - Explicit top-level False always takes precedence.
        - Conflicting signals default to preservation (False).
        - Missing/invalid values normalize to None (unknown), never True.
        """
        raw = raw_captured if isinstance(raw_captured, dict) else {}
        top_whole = normalize_completeness_flag(getattr(payload, "capture_complete", None))
        raw_whole = normalize_completeness_flag(raw.get("capture_complete"))

        def _resolve_aspect(top_attr: str, raw_key: str) -> bool | None:
            top_aspect = normalize_completeness_flag(getattr(payload, top_attr, None))
            raw_aspect = normalize_completeness_flag(raw.get(raw_key))
            if top_whole is False or top_aspect is False:
                return False
            if raw_whole is False or raw_aspect is False:
                return False
            if top_whole is True or top_aspect is True or raw_whole is True or raw_aspect is True:
                return True
            return None

        whole_resolved: bool | None
        if top_whole is False or raw_whole is False:
            whole_resolved = False
        elif top_whole is True or raw_whole is True:
            whole_resolved = True
        else:
            whole_resolved = None

        return {
            "whole": whole_resolved,
            "media": _resolve_aspect("media_complete", "media_complete"),
            "caption": _resolve_aspect("caption_complete", "caption_complete"),
            "comments": _resolve_aspect("comments_complete", "comments_complete"),
        }

    @classmethod
    def compute_material_evidence_fingerprint(cls, fields: dict[str, Any]) -> str:
        """
        Computes a canonical SHA-256 digest over material analysis inputs so recapture
        triggers incremental reanalysis ONLY when substantive evidence actually changed.
        """
        norm_tags = sorted(
            {
                str(t).strip().lower()
                for t in (fields.get("hashtags") or [])
                if str(t).strip()
            }
        )
        norm_comments: list[dict[str, str]] = []
        for c in fields.get("top_comments") or []:
            if isinstance(c, dict):
                author_s = str(c.get("author") or "").strip().lower()
                text_s = " ".join(str(c.get("text") or "").split())
            else:
                author_s = ""
                text_s = " ".join(str(c or "").split())
            if text_s:
                norm_comments.append({"author": author_s, "text": text_s})

        norm_media: list[dict[str, str]] = []
        for m in fields.get("media_urls") or []:
            url_s = cls._media_item_url(m)
            if not url_s:
                continue
            norm_media.append(
                {
                    "url": normalize_media_identity_url(url_s),
                    "kind": cls._media_item_kind(m),
                }
            )

        raw_unsup = fields.get("unsupported_media")
        if raw_unsup is None and isinstance(fields.get("raw_captured"), dict):
            raw_unsup = fields["raw_captured"].get("unsupported_media")
        norm_unsup = sorted(
            {
                (
                    str(u.get("kind") or "unknown").strip().lower(),
                    str(u.get("scheme") or "unknown").strip().lower(),
                )
                for u in (raw_unsup or [])
                if isinstance(u, dict)
            }
        )

        canonical = {
            "author": str(fields.get("author") or "").strip(),
            "caption": str(fields.get("caption") or "").strip(),
            "hashtags": norm_tags,
            "top_comments": norm_comments,
            "media_type": str(fields.get("media_type") or "unknown").strip().lower(),
            "media_urls": norm_media,
            "unsupported_media": [{"kind": k, "scheme": s} for k, s in norm_unsup],
        }
        serialized = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @classmethod
    def _merge_captured_media_with_meta(
        cls,
        existing_media: list[Any],
        existing_type: str,
        new_media: list[Any],
        new_type: str,
        *,
        existing_source: str | None,
        new_source: str | None,
        capture_complete: bool | None = None,
        media_complete: bool | None = None,
    ) -> tuple[list[Any], str, dict[str, Any]]:
        effective_media_complete = (
            media_complete
            if media_complete is not None
            else (capture_complete if isinstance(capture_complete, bool) else None)
        )
        old_clean = cls._dedupe_media_items(existing_media)
        new_clean = cls._dedupe_media_items(new_media)
        if not new_clean:
            return (
                old_clean,
                (new_type if existing_type == "unknown" and new_type != "unknown" else existing_type),
                {"status": "preserved_prior_empty_incoming", "order_ambiguous": False},
            )
        if not old_clean:
            return (
                new_clean,
                (new_type if new_type != "unknown" else existing_type),
                {"status": "initial_capture", "order_ambiguous": False},
            )

        def _has_video(items: list[Any]) -> bool:
            return any(cls._media_item_kind(it) == "video" for it in items)

        def _as_ambiguous_item(item: Any) -> Any:
            if isinstance(item, dict):
                copy_item = dict(item)
                copy_item.pop("index", None)
                copy_item["order_confirmed"] = False
                return copy_item
            return item

        old_has_video = _has_video(old_clean) or existing_type in ("video", "reel")
        new_has_video = _has_video(new_clean) or new_type in ("video", "reel")
        old_rank = cls._capture_source_rank(existing_source)
        new_rank = cls._capture_source_rank(new_source)
        is_grid = str(new_source or "").lower() == "saved_tab"

        # 1. Grid captures must never degrade or pollute richer existing evidence
        if is_grid and (old_rank > 1 or len(old_clean) > 1 or old_has_video):
            return (
                cls._refresh_signed_urls(old_clean, new_clean),
                existing_type,
                {"status": "preserved_prior_over_grid", "order_ambiguous": False},
            )

        old_keys = [cls._media_identity_key(x) for x in old_clean]
        new_keys = [cls._media_identity_key(x) for x in new_clean]
        old_set = set(old_keys)
        new_set = set(new_keys)
        overlap_set = old_set & new_set
        new_by_key = {k: it for k, it in zip(new_keys, new_clean)}
        old_by_key = {k: it for k, it in zip(old_keys, old_clean)}

        # 2. Video/Reel evidence must never be downgraded to thumbnail-only
        if old_has_video and not _has_video(new_clean):
            if existing_type in ("reel", "video") or not overlap_set:
                return (
                    cls._refresh_signed_urls(old_clean, new_clean),
                    existing_type,
                    {"status": "preserved_video_over_thumbnail", "order_ambiguous": False},
                )

        # 3. Confirmed complete replacement (strictly validated media completeness or grid-tile -> authoritative upgrade)
        explicit_complete = (effective_media_complete is True) and not is_grid and new_rank >= old_rank
        grid_tile_upgrade = (
            str(existing_source or "").lower() == "saved_tab"
            and new_rank > old_rank
            and len(old_clean) <= 1
            and existing_type in ("unknown", "image")
            and effective_media_complete is not False
        )
        if explicit_complete or grid_tile_upgrade:
            replaced: list[Any] = []
            for idx, item in enumerate(new_clean):
                key = cls._media_identity_key(item)
                prev = old_by_key.get(key)
                merged_item = cls._prefer_higher_fidelity_item(prev, item, preserve_index=False) if prev is not None else item
                if isinstance(merged_item, dict) and "index" not in merged_item:
                    merged_item["index"] = idx
                replaced.append(merged_item)
            merged_type = new_type if new_type != "unknown" else existing_type
            if len(replaced) > 1 and merged_type in ("unknown", "image"):
                merged_type = "carousel"
            elif new_has_video and not old_has_video and new_type in ("video", "reel"):
                merged_type = new_type
            return replaced, merged_type, {"status": "confirmed_complete_replacement", "order_ambiguous": False}

        # 4. Exact identity set -> signed URL refresh / fidelity upgrade in existing order
        if old_set == new_set:
            same_order = old_keys == new_keys
            merged_type = new_type if (existing_type == "unknown" and new_type != "unknown") else existing_type
            if new_has_video and not old_has_video and new_type in ("video", "reel"):
                merged_type = new_type
            return (
                cls._refresh_signed_urls(old_clean, new_clean),
                merged_type,
                {"status": "signed_url_refresh", "order_ambiguous": not same_order},
            )

        # 5. Incoming is a strict subset of already-captured items (e.g. 2->1, 3->2, 5->2)
        if new_set < old_set:
            return (
                cls._refresh_signed_urls(old_clean, new_clean),
                existing_type,
                {"status": "preserved_prior_over_subset", "order_ambiguous": False},
            )

        # 6. Incoming is a strict superset containing ALL prior items plus unseen items (e.g. [A,B] -> [A,B,C,D])
        if old_set < new_set:
            preserved_rel_order = [k for k in new_keys if k in old_set] == old_keys
            upgraded: list[Any] = []
            for idx, item in enumerate(new_clean):
                key = cls._media_identity_key(item)
                prev = old_by_key.get(key)
                merged_item = (
                    cls._prefer_higher_fidelity_item(prev, item, preserve_index=preserved_rel_order)
                    if prev is not None
                    else item
                )
                if isinstance(merged_item, dict):
                    if preserved_rel_order:
                        merged_item.setdefault("index", idx)
                    else:
                        merged_item = _as_ambiguous_item(merged_item)
                upgraded.append(merged_item)
            merged_type = new_type if new_type != "unknown" else existing_type
            if len(upgraded) > 1 and existing_type != "reel" and merged_type in ("unknown", "image"):
                merged_type = "carousel"
            return (
                upgraded,
                merged_type,
                {
                    "status": "superset_expansion",
                    "order_ambiguous": not preserved_rel_order,
                    "old_count": len(old_clean),
                    "new_count": len(new_clean),
                    "merged_count": len(upgraded),
                },
            )

        # 7. Overlapping partial captures (e.g. [A,B] -> [B,C,D], [B,C,D] -> [A,B], [A,B,C] -> [C,D,E,F])
        if overlap_set:
            refreshed_old = cls._refresh_signed_urls(old_clean, new_clean)
            suffix_overlap = 0
            for k in range(min(len(old_keys), len(new_keys)), 0, -1):
                if old_keys[-k:] == new_keys[:k]:
                    suffix_overlap = k
                    break
            prefix_overlap = 0
            if suffix_overlap == 0:
                for k in range(min(len(old_keys), len(new_keys)), 0, -1):
                    if new_keys[-k:] == old_keys[:k]:
                        prefix_overlap = k
                        break

            if suffix_overlap > 0:
                raw_merged = refreshed_old + [
                    it for k_it, it in zip(new_keys[suffix_overlap:], new_clean[suffix_overlap:]) if k_it not in old_set
                ]
            elif prefix_overlap > 0:
                prefix_new = [
                    it for k_it, it in zip(new_keys[:-prefix_overlap], new_clean[:-prefix_overlap]) if k_it not in old_set
                ]
                raw_merged = prefix_new + refreshed_old
            else:
                raw_merged = refreshed_old + [
                    it for k_it, it in zip(new_keys, new_clean) if k_it not in old_set
                ]

            deduped = cls._dedupe_media_items(raw_merged)
            # Never invent a definitive carousel ordering across partial windows
            ambiguous_merged = [_as_ambiguous_item(it) for it in deduped]
            merged_type = existing_type if existing_type != "unknown" else new_type
            if len(ambiguous_merged) > 1 and existing_type != "reel" and (merged_type in ("unknown", "image") or new_type == "carousel"):
                merged_type = "carousel"
            elif new_has_video and merged_type in ("unknown", "image"):
                merged_type = new_type if new_type in ("video", "reel") else merged_type
            return (
                ambiguous_merged,
                merged_type,
                {
                    "status": "merged_partial_overlap",
                    "order_ambiguous": True,
                    "old_count": len(old_clean),
                    "new_count": len(new_clean),
                    "merged_count": len(ambiguous_merged),
                    "overlap_count": len(overlap_set),
                },
            )

        # 8. Completely disjoint partial captures without completeness proof:
        # Preserve prior media rather than assuming larger incoming count is complete or concatenating blindly.
        return (
            old_clean,
            existing_type,
            {
                "status": "preserved_prior_disjoint_partial",
                "order_ambiguous": True,
                "old_count": len(old_clean),
                "rejected_incoming_count": len(new_clean),
            },
        )

    @classmethod
    def _merge_captured_media(
        cls,
        existing_media: list[Any],
        existing_type: str,
        new_media: list[Any],
        new_type: str,
        *,
        existing_source: str | None,
        new_source: str | None,
        capture_complete: bool = False,
    ) -> tuple[list[Any], str]:
        merged_media, merged_type, _meta = cls._merge_captured_media_with_meta(
            existing_media,
            existing_type,
            new_media,
            new_type,
            existing_source=existing_source,
            new_source=new_source,
            capture_complete=capture_complete,
        )
        return merged_media, merged_type

    @classmethod
    def _merge_captured_comments(
        cls,
        existing_comments: list[Any],
        new_comments: list[Any],
        *,
        existing_source: str | None = None,
        new_source: str | None = None,
        capture_complete: bool = False,
    ) -> list[Any]:
        if not new_comments:
            return existing_comments
        if not existing_comments:
            return new_comments
        old_rank = cls._capture_source_rank(existing_source)
        new_rank = cls._capture_source_rank(new_source)
        # Never let low-trust saved_tab grid tiles overwrite or pollute detail/manual comments
        if str(new_source or "").lower() == "saved_tab" and old_rank > 1:
            return existing_comments

        def _comment_key(c: Any) -> tuple[str, str]:
            if isinstance(c, dict):
                norm_text = " ".join(str(c.get("text") or "").split())
                return (str(c.get("author") or "").strip().lower(), norm_text)
            return ("", " ".join(str(c or "").split()))

        existing_keys = {_comment_key(c) for c in existing_comments if _comment_key(c)[1]}
        new_keys = {_comment_key(c) for c in new_comments if _comment_key(c)[1]}
        # If incoming is disjoint from existing at equal/lower trust without completeness confirmation,
        # avoid blindly concatenating potentially unrelated DOM comments when prior set is already substantive.
        if (
            not capture_complete
            and new_rank <= old_rank
            and existing_keys
            and new_keys
            and not (existing_keys & new_keys)
            and len(existing_comments) >= 2
        ):
            return existing_comments

        merged: list[Any] = []
        index_by_key: dict[tuple[str, str], int] = {}
        for item in [*existing_comments, *new_comments]:
            key = _comment_key(item)
            if not key[1]:
                continue
            if key in index_by_key:
                idx = index_by_key[key]
                prev = merged[idx]
                if isinstance(prev, dict) and isinstance(item, dict):
                    if int(item.get("likes") or 0) > int(prev.get("likes") or 0):
                        merged[idx] = item
            else:
                index_by_key[key] = len(merged)
                merged.append(item)
        return merged[:50]

    def upsert_captured_post(self, payload: PostCaptureRequest) -> tuple[dict[str, Any], bool]:
        """Stores raw post immediately before any analysis, preserving richer prior captures."""
        now = utc_now_iso()
        normalized_url = payload.url.strip().rstrip("/")
        raw_dump = payload.model_dump()
        platform_post_id = (getattr(payload, "platform_post_id", None) or payload.shortcode or "").strip() or None
        new_comments = [c.model_dump() if hasattr(c, "model_dump") else c for c in payload.top_comments]
        new_media = [m.model_dump() if hasattr(m, "model_dump") else m for m in payload.media_urls]

        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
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
            if existing is None and platform_post_id:
                existing = conn.execute(
                    "SELECT * FROM posts WHERE platform = ? AND platform_post_id = ? LIMIT 1",
                    (payload.platform, platform_post_id),
                ).fetchone()

            if existing is None:
                post_id = str(uuid.uuid4())
                initial_progress = build_initial_progress(captured_at=now)
                init_priv = classify_post_privacy(
                    {
                        "raw_captured": raw_dump,
                        "hashtags": payload.hashtags,
                        "user_tags": [],
                    }
                )
                init_is_priv = 1 if init_priv.private_post_restricted else 0
                init_is_sens = 1 if init_priv.sensitive_media_restricted else 0
                init_priv_src = "capture" if (init_is_priv or init_is_sens) else "default"
                conn.execute(
                    """
                    INSERT INTO posts (
                        id, url, platform, shortcode, platform_post_id, author, caption, hashtags_json,
                        posted_at, top_comments_json, media_urls_json, media_type,
                        raw_captured_json, analysis_progress_json, evidence_revision,
                        analysis_evidence_revision, analysis_stale,
                        privacy_is_private, privacy_sensitive_media, privacy_source, privacy_revision, analysis_privacy_revision,
                        status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, 0, ?, ?, ?, 1, 0, 'pending_analysis', ?, ?)
                    """,
                    (
                        post_id,
                        normalized_url,
                        payload.platform,
                        payload.shortcode,
                        platform_post_id,
                        payload.author,
                        payload.caption,
                        _json_dumps(payload.hashtags),
                        payload.posted_at,
                        _json_dumps(new_comments),
                        _json_dumps(new_media),
                        payload.media_type,
                        _json_dumps(raw_dump),
                        _json_dumps(initial_progress),
                        init_is_priv,
                        init_is_sens,
                        init_priv_src,
                        now,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
                out = self.row_to_post_dict(row)
                out["evidence_changed"] = True
                return out, True

            # Merge captured metadata using provenance/strict-completeness rules so weaker captures
            # or unconfirmed partials never overwrite richer existing data.
            post_id = existing["id"]
            old_raw = _json_loads(existing["raw_captured_json"], {})
            old_source = old_raw.get("source")
            old_rank = self._capture_source_rank(old_source)
            new_rank = self._capture_source_rank(payload.source)
            completeness = self.resolve_capture_completeness(payload, payload.raw_captured)
            media_complete_flag = completeness["media"]
            caption_complete_flag = completeness["caption"]
            comments_complete_flag = completeness["comments"]

            old_caption = existing["caption"] or ""
            new_caption = (payload.caption or "").strip()
            merged_caption: str | None = existing["caption"]
            if new_caption:
                old_s = old_caption.strip()
                new_trunc = self._is_caption_truncated(new_caption)
                old_trunc = self._is_caption_truncated(old_s)
                if not old_s:
                    merged_caption = payload.caption
                elif new_caption == old_s:
                    merged_caption = existing["caption"]
                elif caption_complete_flag is True and not new_trunc and new_rank >= old_rank:
                    merged_caption = payload.caption
                elif caption_complete_flag is False and len(new_caption) < len(old_s):
                    merged_caption = existing["caption"]
                elif new_trunc and not old_trunc:
                    merged_caption = existing["caption"]
                elif not new_trunc and old_trunc:
                    merged_caption = payload.caption
                elif new_trunc and old_trunc:
                    merged_caption = payload.caption if len(new_caption) >= len(old_s) else existing["caption"]
                elif new_rank < old_rank and len(new_caption) < len(old_s):
                    merged_caption = existing["caption"]
                elif len(new_caption) < len(old_s) and (
                    old_s.startswith(new_caption)
                    or new_caption in old_s
                    or (caption_complete_flag is not True and len(old_s) > 40 and len(new_caption) < len(old_s) * 0.5)
                ):
                    # Shorter snippet/partial capture without completeness confirmation must not replace richer caption
                    merged_caption = existing["caption"]
                elif new_rank >= old_rank:
                    merged_caption = payload.caption
                else:
                    merged_caption = existing["caption"]

            old_tags = _json_loads(existing["hashtags_json"], [])
            if str(payload.source or "").lower() == "saved_tab" and old_rank > 1 and old_tags:
                merged_hashtags = list(old_tags)
            else:
                merged_hashtags = list(old_tags)
                seen_tags = {str(t).lower() for t in merged_hashtags}
                for tag in payload.hashtags:
                    t_str = str(tag)
                    if t_str and t_str.lower() not in seen_tags:
                        merged_hashtags.append(t_str)
                        seen_tags.add(t_str.lower())

            old_comments = _json_loads(existing["top_comments_json"], [])
            merged_comments = self._merge_captured_comments(
                old_comments,
                new_comments,
                existing_source=old_source,
                new_source=payload.source,
                capture_complete=(comments_complete_flag is True),
            )

            old_media = _json_loads(existing["media_urls_json"], [])
            merged_media, merged_media_type, media_merge_meta = self._merge_captured_media_with_meta(
                old_media,
                existing["media_type"] or "unknown",
                new_media,
                payload.media_type or "unknown",
                existing_source=old_source,
                new_source=payload.source,
                media_complete=media_complete_flag,
            )

            row_keys = set(existing.keys())
            existing_user_tags = _json_loads(existing["user_tags_json"], [])
            cur_is_priv = bool(existing["privacy_is_private"]) if "privacy_is_private" in row_keys else False
            cur_is_sens = bool(existing["privacy_sensitive_media"]) if "privacy_sensitive_media" in row_keys else False
            cur_priv_src = str(existing["privacy_source"] or "default") if "privacy_source" in row_keys else "default"
            cur_priv_rev = int(existing["privacy_revision"] or 1) if "privacy_revision" in row_keys else 1

            merged_raw = dict(old_raw)
            for key, val in raw_dump.items():
                if key == "unsupported_media":
                    prior_unsup = list(merged_raw.get("unsupported_media") or [])
                    for entry in val or []:
                        if entry not in prior_unsup:
                            prior_unsup.append(entry)
                    merged_raw["unsupported_media"] = prior_unsup
                elif key == "source":
                    if new_rank >= old_rank and val:
                        merged_raw["source"] = val
                elif key == "from_grid_tile":
                    if old_rank <= 1:
                        merged_raw["from_grid_tile"] = val
                elif key in ("capture_complete", "media_complete", "caption_complete", "comments_complete", "raw_captured"):
                    continue
                elif val not in (None, "", [], {}):
                    if key == "caption" and merged_caption:
                        merged_raw["caption"] = merged_caption
                    elif key == "media_urls":
                        merged_raw["media_urls"] = merged_media
                    elif key == "top_comments":
                        merged_raw["top_comments"] = merged_comments
                    elif key == "hashtags":
                        merged_raw["hashtags"] = merged_hashtags
                    elif key == "media_type":
                        merged_raw["media_type"] = merged_media_type
                    else:
                        merged_raw[key] = val

            merged_nested_raw, next_is_priv, next_is_sens, next_priv_src = merge_capture_privacy_and_raw_captured(
                old_raw,
                payload.raw_captured,
                existing_is_private=cur_is_priv,
                existing_sensitive_media=cur_is_sens,
                existing_privacy_source=cur_priv_src,
                merged_hashtags=merged_hashtags,
                existing_user_tags=existing_user_tags,
            )
            merged_raw["raw_captured"] = merged_nested_raw
            merged_raw["media_urls"] = merged_media
            merged_raw["media_type"] = merged_media_type
            merged_raw["top_comments"] = merged_comments
            merged_raw["hashtags"] = merged_hashtags
            merged_raw["completeness_resolved"] = completeness
            if media_merge_meta:
                merged_raw["media_merge"] = media_merge_meta

            old_priv_class = classify_post_privacy(
                {
                    "privacy_is_private": cur_is_priv,
                    "privacy_sensitive_media": cur_is_sens,
                    "privacy_source": cur_priv_src,
                    "raw_captured": old_raw,
                    "hashtags": old_tags,
                    "user_tags": existing_user_tags,
                }
            )
            new_priv_class = classify_post_privacy(
                {
                    "privacy_is_private": next_is_priv,
                    "privacy_sensitive_media": next_is_sens,
                    "privacy_source": next_priv_src,
                    "raw_captured": merged_raw,
                    "hashtags": merged_hashtags,
                    "user_tags": existing_user_tags,
                }
            )
            privacy_escalated = (
                (not old_priv_class.private_post_restricted and new_priv_class.private_post_restricted)
                or (not old_priv_class.sensitive_media_restricted and new_priv_class.sensitive_media_restricted)
                or (bool(next_is_priv) != bool(cur_is_priv))
                or (bool(next_is_sens) != bool(cur_is_sens))
            )

            merged_author = existing["author"]
            if payload.author and payload.author.strip():
                if not merged_author or new_rank >= old_rank:
                    merged_author = payload.author.strip()

            before_fp = self.compute_material_evidence_fingerprint(
                {
                    "author": existing["author"],
                    "caption": existing["caption"],
                    "hashtags": old_tags,
                    "top_comments": old_comments,
                    "media_type": existing["media_type"],
                    "media_urls": old_media,
                    "raw_captured": old_raw,
                }
            )
            after_fp = self.compute_material_evidence_fingerprint(
                {
                    "author": merged_author,
                    "caption": merged_caption,
                    "hashtags": merged_hashtags,
                    "top_comments": merged_comments,
                    "media_type": merged_media_type,
                    "media_urls": merged_media,
                    "raw_captured": merged_raw,
                }
            )
            evidence_changed = (before_fp != after_fp) or privacy_escalated

            cur_ev_rev = int(existing["evidence_revision"] or 1) if "evidence_revision" in row_keys else 1
            cur_stale = int(existing["analysis_stale"] or 0) if "analysis_stale" in row_keys else 0
            cur_reanalysis = int(existing["reanalysis_in_progress"] or 0) if "reanalysis_in_progress" in row_keys else 0
            snapshot_json = existing["previous_analysis_json"] if "previous_analysis_json" in row_keys else None

            new_priv_rev = (cur_priv_rev + 1) if privacy_escalated else cur_priv_rev
            new_ev_rev = cur_ev_rev
            new_stale = cur_stale
            new_reanalysis = cur_reanalysis
            if evidence_changed:
                new_ev_rev = cur_ev_rev + 1
                has_prior = bool(
                    existing["status"] in ("analyzed", "needs_review")
                    or (existing["ai_summary"] and existing["analyzed_at"])
                )
                if has_prior:
                    if not snapshot_json:
                        snapshot_json = _json_dumps(self._build_analysis_snapshot_dict(existing))
                    new_stale = 1
                    new_reanalysis = 1
                elif existing["status"] == "analyzing":
                    new_stale = 1
                    new_reanalysis = 1

                # If an analysis job is currently running on this post, retain a follow-up refresh
                # without creating a second active job.
                conn.execute(
                    """
                    UPDATE analysis_jobs
                    SET followup_requested = 1, updated_at = ?
                    WHERE post_id = ? AND status = 'running'
                    """,
                    (now, post_id),
                )

            conn.execute(
                """
                UPDATE posts
                SET shortcode = COALESCE(?, shortcode),
                    platform_post_id = COALESCE(?, platform_post_id),
                    author = COALESCE(?, author),
                    caption = ?,
                    hashtags_json = ?,
                    posted_at = COALESCE(?, posted_at),
                    top_comments_json = ?,
                    media_urls_json = ?,
                    media_type = ?,
                    raw_captured_json = ?,
                    previous_analysis_json = COALESCE(?, previous_analysis_json),
                    evidence_revision = ?,
                    analysis_stale = ?,
                    reanalysis_in_progress = ?,
                    privacy_is_private = ?,
                    privacy_sensitive_media = ?,
                    privacy_source = ?,
                    privacy_revision = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    payload.shortcode,
                    platform_post_id,
                    merged_author,
                    merged_caption,
                    _json_dumps(merged_hashtags),
                    payload.posted_at,
                    _json_dumps(merged_comments),
                    _json_dumps(merged_media),
                    merged_media_type,
                    _json_dumps(merged_raw),
                    snapshot_json,
                    new_ev_rev,
                    new_stale,
                    new_reanalysis,
                    1 if next_is_priv else 0,
                    1 if next_is_sens else 0,
                    next_priv_src,
                    new_priv_rev,
                    now,
                    post_id,
                ),
            )
            row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            out = self.row_to_post_dict(row)
            out["evidence_changed"] = bool(evidence_changed)
            return out, False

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

    def update_post_fields(
        self,
        post_id: str,
        fields: dict[str, Any],
        *,
        increment_edit_revision: bool = False,
        job_lease: JobLeaseContext | dict[str, Any] | None = None,
        confirmed_by_user: bool = False,
    ) -> dict[str, Any] | None:
        if not fields and not increment_edit_revision:
            return self.get_post(post_id)

        tag_or_priv_keys = {"user_tags", "hashtags", "privacy_is_private", "privacy_sensitive_media"}
        if job_lease is None and tag_or_priv_keys.intersection(fields.keys()):
            explicit_priv = bool(fields["privacy_is_private"]) if "privacy_is_private" in fields else None
            explicit_sens = bool(fields["privacy_sensitive_media"]) if "privacy_sensitive_media" in fields else None
            remaining = {
                k: v for k, v in fields.items() if k not in ("privacy_is_private", "privacy_sensitive_media")
            }
            return self.apply_post_update_atomically(
                post_id,
                fields=remaining,
                is_private=explicit_priv,
                sensitive_media=explicit_sens,
                confirmed_by_user=confirmed_by_user,
                increment_edit_revision=increment_edit_revision,
                record_history=False,
            )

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
            "previous_analysis": "previous_analysis_json",
        }
        assignments: list[str] = []
        values: list[Any] = []
        for k, v in fields.items():
            if k in json_map:
                assignments.append(f"{json_map[k]} = ?")
                values.append(_json_dumps(v) if v is not None else None)
            elif k in ("signals_mismatch", "move_confirmed", "reanalysis_in_progress", "privacy_is_private", "privacy_sensitive_media"):
                assignments.append(f"{k} = ?")
                values.append(1 if v else 0)
            else:
                assignments.append(f"{k} = ?")
                values.append(v)

        if increment_edit_revision:
            assignments.append("edit_revision = COALESCE(edit_revision, 0) + 1")

        assignments.append("updated_at = ?")
        now = utc_now_iso()
        values.append(now)
        values.append(post_id)

        sql = f"UPDATE posts SET {', '.join(assignments)} WHERE id = ?"
        with self.connect() as conn:
            if job_lease is not None:
                conn.execute("BEGIN IMMEDIATE")
                if not self._verify_job_lease_conn(conn, job_lease, now_iso=now):
                    raise StaleLeaseError(f"Stale or expired lease blocked update_post_fields for post {post_id}")
            conn.execute(sql, values)
        return self.get_post(post_id)

    def apply_post_update_atomically(
        self,
        post_id: str,
        *,
        fields: dict[str, Any] | None = None,
        is_private: bool | None = None,
        sensitive_media: bool | None = None,
        confirmed_by_user: bool = False,
        increment_edit_revision: bool = True,
        record_history: bool = True,
    ) -> dict[str, Any] | None:
        """
        Atomically validates and commits ordinary post field edits, tag-induced privacy
        transitions, explicit privacy flag changes, revision increments, collection creation,
        and correction history in a single SQLite BEGIN IMMEDIATE transaction.
        Rejected requests commit zero changes.
        """
        now = utc_now_iso()
        incoming = dict(fields or {})
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            if not row:
                return None

            row_keys = set(row.keys())
            cur_dict = self.row_to_post_dict(row, include_history=False)
            cur_class = classify_post_privacy(cur_dict)
            cur_is_priv = bool(cur_class.private_post_restricted)
            cur_is_sens = bool(cur_class.sensitive_media_restricted)
            cur_priv_src = str(row["privacy_source"] or "default") if "privacy_source" in row_keys else "default"
            cur_priv_rev = int(row["privacy_revision"] or 1) if "privacy_revision" in row_keys else 1
            cur_ev_rev = int(row["evidence_revision"] or 1) if "evidence_revision" in row_keys else 1

            cur_user_tags = list(_json_loads(row["user_tags_json"], []))
            cur_hashtags = list(_json_loads(row["hashtags_json"], []))
            raw_outer = _json_loads(row["raw_captured_json"], {})
            if not isinstance(raw_outer, dict):
                raw_outer = {}

            has_user_tags_edit = "user_tags" in incoming and incoming["user_tags"] is not None
            has_hashtags_edit = "hashtags" in incoming and incoming["hashtags"] is not None
            next_user_tags = list(incoming["user_tags"]) if has_user_tags_edit else list(cur_user_tags)
            next_hashtags = list(incoming["hashtags"]) if has_hashtags_edit else list(cur_hashtags)

            old_ut_priv, old_ut_sens = extract_tag_privacy_flags(cur_user_tags)
            new_ut_priv, new_ut_sens = extract_tag_privacy_flags(next_user_tags)
            old_ht_priv, old_ht_sens = extract_tag_privacy_flags(cur_hashtags)
            new_ht_priv, new_ht_sens = extract_tag_privacy_flags(next_hashtags)

            if (is_private is False and (new_ut_priv or (has_hashtags_edit and new_ht_priv))) or (
                sensitive_media is False and (new_ut_sens or (has_hashtags_edit and new_ht_sens))
            ):
                raise ValueError(
                    "Cannot simultaneously include privacy-restrictive tags and set privacy flag to False."
                )

            removed_priv_tag = (has_user_tags_edit and old_ut_priv and not new_ut_priv) or (
                has_hashtags_edit and old_ht_priv and not new_ht_priv
            )
            removed_sens_tag = (has_user_tags_edit and old_ut_sens and not new_ut_sens) or (
                has_hashtags_edit and old_ht_sens and not new_ht_sens
            )

            explicit_relax_priv = (is_private is False) and cur_is_priv
            explicit_relax_sens = (sensitive_media is False) and cur_is_sens
            tag_relax_priv = removed_priv_tag and (is_private is not True)
            tag_relax_sens = removed_sens_tag and (sensitive_media is not True)

            if (explicit_relax_priv or explicit_relax_sens or tag_relax_priv or tag_relax_sens) and not confirmed_by_user:
                raise PermissionError(
                    "Explicit user confirmation (confirm_privacy_relaxation=true) is required to relax active privacy restrictions or remove privacy tags."
                )

            relaxing_private = explicit_relax_priv or (tag_relax_priv and confirmed_by_user and is_private is None)
            relaxing_sensitive = explicit_relax_sens or (tag_relax_sens and confirmed_by_user and sensitive_media is None)

            target_priv = (
                False
                if relaxing_private
                else bool(cur_is_priv or (is_private is True) or new_ut_priv or new_ht_priv)
            )
            target_sens = (
                False
                if relaxing_sensitive
                else bool(cur_is_sens or (sensitive_media is True) or new_ut_sens or new_ht_sens)
            )
            privacy_changed = (target_priv != cur_is_priv) or (target_sens != cur_is_sens)

            if relaxing_private or relaxing_sensitive:
                raw_outer = strip_privacy_flags_for_explicit_relaxation(
                    raw_outer,
                    clear_private=relaxing_private,
                    clear_sensitive=relaxing_sensitive,
                )
            if relaxing_private:
                next_hashtags = [t for t in next_hashtags if normalize_privacy_tag(t) not in _PRIVATE_POST_TAGS]
                next_user_tags = [t for t in next_user_tags if normalize_privacy_tag(t) not in _PRIVATE_POST_TAGS]
            if relaxing_sensitive:
                next_hashtags = [t for t in next_hashtags if normalize_privacy_tag(t) not in _SENSITIVE_MEDIA_TAGS]
                next_user_tags = [t for t in next_user_tags if normalize_privacy_tag(t) not in _SENSITIVE_MEDIA_TAGS]

            nested = raw_outer.get("raw_captured") if isinstance(raw_outer.get("raw_captured"), dict) else {}
            nested = dict(nested) if isinstance(nested, dict) else {}
            if target_priv:
                nested["is_private"] = True
            if target_sens:
                nested["sensitive_media"] = True
            raw_outer["raw_captured"] = nested
            raw_outer["hashtags"] = next_hashtags

            new_priv_rev = (cur_priv_rev + 1) if privacy_changed else cur_priv_rev
            new_ev_rev = (cur_ev_rev + 1) if privacy_changed else cur_ev_rev
            new_stale = int(row["analysis_stale"] or 0) if "analysis_stale" in row_keys else 0
            snapshot_json = row["previous_analysis_json"] if "previous_analysis_json" in row_keys else None

            if privacy_changed:
                has_prior = bool(row["status"] in ("analyzed", "needs_review") or (row["ai_summary"] and row["analyzed_at"]))
                if has_prior and not snapshot_json:
                    snapshot_json = _json_dumps(self._build_analysis_snapshot_dict(row))
                if has_prior or row["status"] == "analyzing":
                    new_stale = 1
                conn.execute(
                    """
                    UPDATE analysis_jobs
                    SET followup_requested = 1, updated_at = ?
                    WHERE post_id = ? AND status = 'running'
                    """,
                    (now, post_id),
                )

            if "final_collection" in incoming and incoming["final_collection"]:
                clean_col = str(incoming["final_collection"]).strip()
                if clean_col:
                    conn.execute(
                        """
                        INSERT INTO collections (name, is_existing_instagram, created_at)
                        VALUES (?, 0, ?)
                        ON CONFLICT(name) DO NOTHING
                        """,
                        (clean_col, now),
                    )
                    incoming["final_collection"] = clean_col
                else:
                    incoming["final_collection"] = None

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
                "previous_analysis": "previous_analysis_json",
            }
            ordinary_changed = bool(incoming)
            assignments: list[str] = []
            values: list[Any] = []
            for k, v in incoming.items():
                if k in ("user_tags", "hashtags", "raw_captured"):
                    continue
                if k in json_map:
                    assignments.append(f"{json_map[k]} = ?")
                    values.append(_json_dumps(v) if v is not None else None)
                elif k in ("signals_mismatch", "move_confirmed", "reanalysis_in_progress"):
                    assignments.append(f"{k} = ?")
                    values.append(1 if v else 0)
                else:
                    assignments.append(f"{k} = ?")
                    values.append(v)

            next_priv_src = (
                "user_explicit"
                if (privacy_changed or is_private is not None or sensitive_media is not None or new_ut_priv or new_ut_sens)
                else cur_priv_src
            )

            assignments.extend(
                [
                    "privacy_is_private = ?",
                    "privacy_sensitive_media = ?",
                    "privacy_source = ?",
                    "privacy_revision = ?",
                    "evidence_revision = ?",
                    "analysis_stale = ?",
                    "previous_analysis_json = COALESCE(?, previous_analysis_json)",
                    "raw_captured_json = ?",
                    "hashtags_json = ?",
                    "user_tags_json = ?",
                ]
            )
            values.extend(
                [
                    1 if target_priv else 0,
                    1 if target_sens else 0,
                    next_priv_src,
                    new_priv_rev,
                    new_ev_rev,
                    new_stale,
                    snapshot_json,
                    _json_dumps(raw_outer),
                    _json_dumps(next_hashtags),
                    _json_dumps(next_user_tags),
                ]
            )
            if increment_edit_revision and (ordinary_changed or privacy_changed):
                assignments.append("edit_revision = COALESCE(edit_revision, 0) + 1")

            assignments.append("updated_at = ?")
            values.append(now)
            values.append(post_id)

            conn.execute(f"UPDATE posts SET {', '.join(assignments)} WHERE id = ?", values)

            if record_history and (ordinary_changed or privacy_changed):
                previous_snapshot: dict[str, Any] = {
                    "user_note": cur_dict.get("user_note"),
                    "user_reason": cur_dict.get("user_reason"),
                    "user_tags": cur_user_tags,
                    "final_collection": cur_dict.get("final_collection"),
                    "suggested_collection": cur_dict.get("suggested_collection"),
                    "why_saved": cur_dict.get("why_saved"),
                    "tags": cur_dict.get("tags", []),
                }
                if privacy_changed or is_private is not None or sensitive_media is not None:
                    previous_snapshot["is_private"] = cur_is_priv
                    previous_snapshot["sensitive_media"] = cur_is_sens

                updated_row_tmp = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
                updated_tmp = self.row_to_post_dict(updated_row_tmp, include_history=False) if updated_row_tmp else {}
                updated_snapshot: dict[str, Any] = {
                    "user_note": updated_tmp.get("user_note"),
                    "user_reason": updated_tmp.get("user_reason"),
                    "user_tags": updated_tmp.get("user_tags", []),
                    "final_collection": updated_tmp.get("final_collection"),
                    "suggested_collection": updated_tmp.get("suggested_collection"),
                    "why_saved": updated_tmp.get("why_saved"),
                    "tags": updated_tmp.get("tags", []),
                }
                if privacy_changed or is_private is not None or sensitive_media is not None:
                    updated_snapshot["is_private"] = target_priv
                    updated_snapshot["sensitive_media"] = target_sens
                    updated_snapshot["confirmed_by_user"] = bool(confirmed_by_user)

                ver_row = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS max_ver FROM correction_history WHERE post_id = ?",
                    (post_id,),
                ).fetchone()
                next_ver = int(ver_row["max_ver"]) + 1
                conn.execute(
                    """
                    INSERT INTO correction_history (
                        post_id, version, previous_json, updated_json,
                        user_note, user_reason, user_tags_json, final_collection, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        post_id,
                        next_ver,
                        _json_dumps(previous_snapshot),
                        _json_dumps(updated_snapshot),
                        updated_tmp.get("user_note"),
                        updated_tmp.get("user_reason"),
                        _json_dumps(updated_tmp.get("user_tags", [])),
                        updated_tmp.get("final_collection"),
                        now,
                    ),
                )

            updated_row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return self.row_to_post_dict(updated_row) if updated_row else None

    def update_post_privacy(
        self,
        post_id: str,
        *,
        is_private: bool | None = None,
        sensitive_media: bool | None = None,
        confirmed_by_user: bool = False,
    ) -> dict[str, Any] | None:
        """
        Single authoritative user-controlled privacy transition entry point.
        Tightening privacy is always permitted. Relaxing an active private or
        sensitive-media restriction requires explicit `confirmed_by_user=True`,
        preserves all local evidence/annotations/previous valid analyses, and
        increments `privacy_revision` cleanly.
        """
        if is_private is None and sensitive_media is None:
            return self.get_post(post_id)
        return self.apply_post_update_atomically(
            post_id,
            is_private=is_private,
            sensitive_media=sensitive_media,
            confirmed_by_user=confirmed_by_user,
            increment_edit_revision=True,
            record_history=True,
        )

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
            # Enforce at most one active job (queued/retry_wait/running) per post regardless of job_type
            existing = conn.execute(
                """
                SELECT id, status, job_type FROM analysis_jobs
                WHERE post_id = ? AND status IN ('queued', 'retry_wait', 'running')
                ORDER BY id DESC
                LIMIT 1
                """,
                (post_id,),
            ).fetchone()
            if existing:
                if existing["status"] in ("queued", "retry_wait") and job_type in ("reanalyze", "reanalysis"):
                    conn.execute(
                        "UPDATE analysis_jobs SET job_type = ?, next_run_at = ?, updated_at = ? WHERE id = ?",
                        (job_type, now, now, existing["id"]),
                    )
                elif existing["status"] == "running" and job_type in ("reanalyze", "reanalysis"):
                    conn.execute(
                        "UPDATE analysis_jobs SET followup_requested = 1, updated_at = ? WHERE id = ?",
                        (now, existing["id"]),
                    )
                return int(existing["id"])
            try:
                cur = conn.execute(
                    """
                    INSERT INTO analysis_jobs (
                        post_id, job_type, status, attempts, max_attempts, next_run_at, payload_json, created_at, updated_at
                    ) VALUES (?, ?, 'queued', 0, ?, ?, ?, ?, ?)
                    """,
                    (post_id, job_type, max_attempts, now, _json_dumps(payload or {}), now, now),
                )
                return int(cur.lastrowid)
            except sqlite3.IntegrityError:
                dup = conn.execute(
                    """
                    SELECT id FROM analysis_jobs
                    WHERE post_id = ? AND status IN ('queued', 'retry_wait', 'running')
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (post_id,),
                ).fetchone()
                if dup:
                    return int(dup["id"])
                raise

    @staticmethod
    def _extract_lease_fields(job_lease: JobLeaseContext | dict[str, Any]) -> tuple[int, str, int | None]:
        if isinstance(job_lease, JobLeaseContext):
            return int(job_lease.job_id), str(job_lease.claim_token), int(job_lease.claim_generation)
        gen = job_lease.get("claim_generation")
        return int(job_lease["job_id"]), str(job_lease["claim_token"] or ""), (int(gen) if gen is not None else None)

    @classmethod
    def _verify_job_lease_conn(
        cls,
        conn: sqlite3.Connection,
        job_lease: JobLeaseContext | dict[str, Any],
        *,
        now_iso: str | None = None,
    ) -> bool:
        job_id, token, gen = cls._extract_lease_fields(job_lease)
        if not token:
            return False
        now = now_iso or utc_now_iso()
        row = conn.execute(
            """
            SELECT 1 FROM analysis_jobs
            WHERE id = ?
              AND status = 'running'
              AND claim_token IS NOT NULL
              AND claim_token = ?
              AND (? IS NULL OR claim_generation = ?)
              AND (lease_expires_at IS NULL OR lease_expires_at > ?)
            """,
            (job_id, token, gen, gen, now),
        ).fetchone()
        return row is not None

    def _claim_or_create_running_job_conn(
        self,
        conn: sqlite3.Connection,
        post_id: str,
        *,
        worker_id: str,
        job_type: str,
        now_iso: str,
        lease_expires_iso: str,
        max_attempts: int = 5,
    ) -> JobLeaseContext:
        post_exists = conn.execute("SELECT 1 FROM posts WHERE id = ?", (post_id,)).fetchone()
        if not post_exists:
            raise ValueError(f"Post {post_id} not found")

        active = conn.execute(
            """
            SELECT id, status, worker_id, claim_generation
            FROM analysis_jobs
            WHERE post_id = ? AND status IN ('queued', 'retry_wait', 'running')
            ORDER BY id DESC
            LIMIT 1
            """,
            (post_id,),
        ).fetchone()

        claim_token = uuid.uuid4().hex
        if active is not None:
            if active["status"] == "running":
                raise AnalysisOwnershipConflictError(
                    post_id,
                    job_id=int(active["id"]),
                    owner=active["worker_id"],
                )
            prev_gen = int(active["claim_generation"] or 0)
            cur = conn.execute(
                """
                UPDATE analysis_jobs
                SET status = 'running',
                    job_type = ?,
                    attempts = attempts + 1,
                    worker_id = ?,
                    claim_token = ?,
                    claim_generation = COALESCE(claim_generation, 0) + 1,
                    heartbeat_at = ?,
                    lease_expires_at = ?,
                    updated_at = ?
                WHERE id = ?
                  AND status IN ('queued', 'retry_wait')
                  AND COALESCE(claim_generation, 0) = ?
                """,
                (job_type, worker_id, claim_token, now_iso, lease_expires_iso, now_iso, active["id"], prev_gen),
            )
            if cur.rowcount == 0:
                raise AnalysisOwnershipConflictError(post_id, job_id=int(active["id"]))
            return JobLeaseContext(
                job_id=int(active["id"]),
                post_id=post_id,
                worker_id=worker_id,
                claim_token=claim_token,
                claim_generation=prev_gen + 1,
                created_for_direct_run=False,
            )

        try:
            cur = conn.execute(
                """
                INSERT INTO analysis_jobs (
                    post_id, job_type, status, attempts, max_attempts, next_run_at, payload_json,
                    worker_id, claim_token, claim_generation, heartbeat_at, lease_expires_at,
                    created_at, updated_at
                ) VALUES (?, ?, 'running', 1, ?, ?, '{}', ?, ?, 1, ?, ?, ?, ?)
                """,
                (
                    post_id,
                    job_type,
                    max_attempts,
                    now_iso,
                    worker_id,
                    claim_token,
                    now_iso,
                    lease_expires_iso,
                    now_iso,
                    now_iso,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise AnalysisOwnershipConflictError(post_id) from exc

        return JobLeaseContext(
            job_id=int(cur.lastrowid),
            post_id=post_id,
            worker_id=worker_id,
            claim_token=claim_token,
            claim_generation=1,
            created_for_direct_run=True,
        )

    def acquire_direct_job_lease(
        self,
        post_id: str,
        *,
        worker_id: str | None = None,
        job_type: str = "reanalyze",
        lease_seconds: int = 300,
        max_attempts: int = 5,
    ) -> JobLeaseContext:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        lease_expires = (now_dt + timedelta(seconds=max(1, int(lease_seconds)))).isoformat()
        owner = (worker_id or f"direct-{uuid.uuid4().hex[:8]}").strip()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._claim_or_create_running_job_conn(
                conn,
                post_id,
                worker_id=owner,
                job_type=job_type,
                now_iso=now,
                lease_expires_iso=lease_expires,
                max_attempts=max_attempts,
            )

    def acquire_direct_job_leases_batch(
        self,
        post_ids: list[str],
        *,
        worker_id: str | None = None,
        job_type: str = "fixture_analysis",
        lease_seconds: int = 300,
        max_attempts: int = 5,
    ) -> list[JobLeaseContext]:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        lease_expires = (now_dt + timedelta(seconds=max(1, int(lease_seconds)))).isoformat()
        owner = (worker_id or f"batch-{uuid.uuid4().hex[:8]}").strip()
        seen: set[str] = set()
        leases: list[JobLeaseContext] = []
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for pid in post_ids:
                if pid in seen:
                    raise AnalysisOwnershipConflictError(pid, detail=f"Duplicate post {pid} in synchronous analysis batch.")
                seen.add(pid)
                leases.append(
                    self._claim_or_create_running_job_conn(
                        conn,
                        pid,
                        worker_id=owner,
                        job_type=job_type,
                        now_iso=now,
                        lease_expires_iso=lease_expires,
                        max_attempts=max_attempts,
                    )
                )
        return leases

    def release_unstarted_direct_leases(self, leases: list[JobLeaseContext]) -> None:
        if not leases:
            return
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for lease in leases:
                if lease.created_for_direct_run:
                    conn.execute(
                        """
                        DELETE FROM analysis_jobs
                        WHERE id = ?
                          AND status = 'running'
                          AND claim_token = ?
                          AND COALESCE(claim_generation, 0) = ?
                        """,
                        (lease.job_id, lease.claim_token, lease.claim_generation),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE analysis_jobs
                        SET status = 'queued',
                            attempts = MAX(0, attempts - 1),
                            worker_id = NULL,
                            claim_token = NULL,
                            lease_expires_at = NULL,
                            heartbeat_at = NULL,
                            updated_at = ?
                        WHERE id = ?
                          AND status = 'running'
                          AND claim_token = ?
                          AND COALESCE(claim_generation, 0) = ?
                        """,
                        (now, lease.job_id, lease.claim_token, lease.claim_generation),
                    )

    def enqueue_reanalysis_safely(
        self,
        post_id: str,
        *,
        job_type: str = "reanalyze",
        max_attempts: int = 5,
        progress: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any] | None]:
        """Atomically validates no job is actively running, snapshots prior analysis, and enqueues reanalysis."""
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            active = conn.execute(
                """
                SELECT id, status, worker_id FROM analysis_jobs
                WHERE post_id = ? AND status IN ('queued', 'retry_wait', 'running')
                ORDER BY id DESC
                LIMIT 1
                """,
                (post_id,),
            ).fetchone()
            if active is not None and active["status"] == "running":
                raise AnalysisOwnershipConflictError(
                    post_id,
                    job_id=int(active["id"]),
                    owner=active["worker_id"],
                )
            updated = self._begin_reanalysis_snapshot_conn(conn, post_id, now=now, progress=progress)
            if updated is None:
                return 0, None
            if active is not None:
                conn.execute(
                    "UPDATE analysis_jobs SET job_type = ?, next_run_at = ?, updated_at = ? WHERE id = ?",
                    (job_type, now, now, active["id"]),
                )
                return int(active["id"]), updated
            cur = conn.execute(
                """
                INSERT INTO analysis_jobs (
                    post_id, job_type, status, attempts, max_attempts, next_run_at, payload_json, created_at, updated_at
                ) VALUES (?, ?, 'queued', 0, ?, ?, '{}', ?, ?)
                """,
                (post_id, job_type, max_attempts, now, now, now),
            )
            return int(cur.lastrowid), updated

    def is_job_lease_valid(self, job_lease: JobLeaseContext | dict[str, Any]) -> bool:
        with self.connect() as conn:
            return self._verify_job_lease_conn(conn, job_lease)

    def fetch_due_job(
        self,
        worker_id: str | None = None,
        lease_seconds: int = 300,
    ) -> dict[str, Any] | None:
        from datetime import timedelta

        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        lease_expires = (now_dt + timedelta(seconds=max(1, int(lease_seconds)))).isoformat()
        owner = (worker_id or "default-worker").strip() or "default-worker"
        claim_token = uuid.uuid4().hex
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT j.* FROM analysis_jobs j
                WHERE j.status IN ('queued', 'retry_wait')
                  AND j.next_run_at <= ?
                  AND NOT EXISTS (
                      SELECT 1 FROM analysis_jobs running
                      WHERE running.post_id = j.post_id AND running.status = 'running'
                  )
                ORDER BY j.created_at ASC
                LIMIT 1
                """,
                (now,),
            ).fetchone()
            if not row:
                return None
            prev_gen = int(row["claim_generation"] or 0) if "claim_generation" in row.keys() else 0
            cur = conn.execute(
                """
                UPDATE analysis_jobs
                SET status = 'running',
                    attempts = attempts + 1,
                    worker_id = ?,
                    claim_token = ?,
                    claim_generation = COALESCE(claim_generation, 0) + 1,
                    heartbeat_at = ?,
                    lease_expires_at = ?,
                    updated_at = ?
                WHERE id = ?
                  AND status IN ('queued', 'retry_wait')
                  AND COALESCE(claim_generation, 0) = ?
                """,
                (owner, claim_token, now, lease_expires, now, row["id"], prev_gen),
            )
            if cur.rowcount == 0:
                return None
            updated = conn.execute("SELECT * FROM analysis_jobs WHERE id = ?", (row["id"],)).fetchone()
            return dict(updated)

    def complete_job(
        self,
        job_id: int,
        *,
        claim_token: str | None = None,
        claim_generation: int | None = None,
    ) -> bool:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            pre = conn.execute(
                """
                SELECT j.post_id, j.max_attempts, COALESCE(j.followup_requested, 0) AS followup_requested,
                       COALESCE(p.evidence_revision, 1) AS evidence_revision,
                       COALESCE(p.analysis_evidence_revision, 0) AS analysis_evidence_revision,
                       COALESCE(p.analysis_stale, 0) AS analysis_stale
                FROM analysis_jobs j
                LEFT JOIN posts p ON p.id = j.post_id
                WHERE j.id = ?
                """,
                (job_id,),
            ).fetchone()
            cur = conn.execute(
                """
                UPDATE analysis_jobs
                SET status = 'completed',
                    last_error = NULL,
                    deferred_reason = NULL,
                    last_error_category = NULL,
                    followup_requested = 0,
                    worker_id = NULL,
                    claim_token = NULL,
                    lease_expires_at = NULL,
                    heartbeat_at = NULL,
                    updated_at = ?
                WHERE id = ?
                  AND status = 'running'
                  AND ((? IS NULL AND claim_token IS NULL) OR (claim_token IS NOT NULL AND claim_token = ?))
                  AND (? IS NULL OR claim_generation = ?)
                  AND (lease_expires_at IS NULL OR lease_expires_at > ?)
                """,
                (now, job_id, claim_token, claim_token, claim_generation, claim_generation, now),
            )
            if cur.rowcount == 0:
                return False
            if pre is not None:
                needs_followup = bool(
                    int(pre["followup_requested"] or 0) == 1
                    or (int(pre["analysis_stale"] or 0) == 1 and int(pre["evidence_revision"] or 1) > int(pre["analysis_evidence_revision"] or 0))
                )
                if needs_followup:
                    existing_active = conn.execute(
                        "SELECT id FROM analysis_jobs WHERE post_id = ? AND status IN ('queued', 'retry_wait', 'running') LIMIT 1",
                        (pre["post_id"],),
                    ).fetchone()
                    if existing_active is None:
                        conn.execute(
                            """
                            INSERT INTO analysis_jobs (
                                post_id, job_type, status, attempts, max_attempts, next_run_at, payload_json, created_at, updated_at
                            ) VALUES (?, 'reanalyze', 'queued', 0, ?, ?, '{}', ?, ?)
                            """,
                            (pre["post_id"], int(pre["max_attempts"] or 5), now, now, now),
                        )
            return True

    def reschedule_job(
        self,
        job_id: int,
        next_run_at: str,
        error_msg: str,
        failed_permanently: bool = False,
        *,
        is_quota_deferral: bool = False,
        error_category: str | None = None,
        claim_token: str | None = None,
        claim_generation: int | None = None,
    ) -> bool:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            pre = conn.execute(
                """
                SELECT j.post_id, j.max_attempts, COALESCE(j.followup_requested, 0) AS followup_requested
                FROM analysis_jobs j
                WHERE j.id = ?
                """,
                (job_id,),
            ).fetchone()
            if is_quota_deferral:
                cur = conn.execute(
                    """
                    UPDATE analysis_jobs
                    SET status = 'retry_wait',
                        attempts = MAX(0, attempts - 1),
                        deferrals_count = COALESCE(deferrals_count, 0) + 1,
                        deferred_reason = ?,
                        last_error_category = ?,
                        next_run_at = ?,
                        last_error = ?,
                        worker_id = NULL,
                        claim_token = NULL,
                        lease_expires_at = NULL,
                        heartbeat_at = NULL,
                        updated_at = ?
                    WHERE id = ?
                      AND status = 'running'
                      AND ((? IS NULL AND claim_token IS NULL) OR (claim_token IS NOT NULL AND claim_token = ?))
                      AND (? IS NULL OR claim_generation = ?)
                      AND (lease_expires_at IS NULL OR lease_expires_at > ?)
                    """,
                    (
                        error_msg,
                        error_category,
                        next_run_at,
                        error_msg,
                        now,
                        job_id,
                        claim_token,
                        claim_token,
                        claim_generation,
                        claim_generation,
                        now,
                    ),
                )
                return cur.rowcount > 0

            new_status = "failed" if failed_permanently else "retry_wait"
            cur = conn.execute(
                """
                UPDATE analysis_jobs
                SET status = ?,
                    deferred_reason = NULL,
                    last_error_category = ?,
                    next_run_at = ?,
                    last_error = ?,
                    followup_requested = CASE WHEN ? = 'failed' THEN 0 ELSE COALESCE(followup_requested, 0) END,
                    worker_id = NULL,
                    claim_token = NULL,
                    lease_expires_at = NULL,
                    heartbeat_at = NULL,
                    updated_at = ?
                WHERE id = ?
                  AND status = 'running'
                  AND ((? IS NULL AND claim_token IS NULL) OR (claim_token IS NOT NULL AND claim_token = ?))
                  AND (? IS NULL OR claim_generation = ?)
                  AND (lease_expires_at IS NULL OR lease_expires_at > ?)
                """,
                (
                    new_status,
                    error_category,
                    next_run_at,
                    error_msg,
                    new_status,
                    now,
                    job_id,
                    claim_token,
                    claim_token,
                    claim_generation,
                    claim_generation,
                    now,
                ),
            )
            if cur.rowcount == 0:
                return False
            if failed_permanently and pre is not None and int(pre["followup_requested"] or 0) == 1:
                existing_active = conn.execute(
                    "SELECT id FROM analysis_jobs WHERE post_id = ? AND status IN ('queued', 'retry_wait', 'running') LIMIT 1",
                    (pre["post_id"],),
                ).fetchone()
                if existing_active is None:
                    conn.execute(
                        """
                        INSERT INTO analysis_jobs (
                            post_id, job_type, status, attempts, max_attempts, next_run_at, payload_json, created_at, updated_at
                        ) VALUES (?, 'reanalyze', 'queued', 0, ?, ?, '{}', ?, ?)
                        """,
                        (pre["post_id"], int(pre["max_attempts"] or 5), now, now, now),
                    )
            return True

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
            "deferred": 0,
            "completed": 0,
            "failed": 0,
            "recoverable_failed": 0,
            "stale_running": 0,
            "total_deferrals": 0,
            "queue_depth": 0,
        }
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        from datetime import timedelta

        legacy_cutoff = (now_dt - timedelta(seconds=300)).isoformat()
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
            def_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM analysis_jobs WHERE status = 'retry_wait' AND deferred_reason IS NOT NULL"
            ).fetchone()
            job_counts["deferred"] = int(def_row["cnt"]) if def_row else 0
            tot_def_row = conn.execute(
                "SELECT COALESCE(SUM(deferrals_count), 0) AS cnt FROM analysis_jobs"
            ).fetchone()
            job_counts["total_deferrals"] = int(tot_def_row["cnt"]) if tot_def_row else 0
            rec_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM analysis_jobs
                WHERE status = 'failed' AND (
                    last_error_category IN (
                        'daily_quota_exhausted', 'quota_exhausted', 'rate_limit',
                        'service_overload', 'timeout_or_network', 'auth_error', 'billing_or_permission'
                    )
                    OR LOWER(COALESCE(last_error, '')) LIKE '%429%'
                    OR LOWER(COALESCE(last_error, '')) LIKE '%quota%'
                )
                """
            ).fetchone()
            job_counts["recoverable_failed"] = int(rec_row["cnt"]) if rec_row else 0
            stale_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM analysis_jobs
                WHERE status = 'running'
                  AND ((lease_expires_at IS NOT NULL AND lease_expires_at <= ?)
                       OR (lease_expires_at IS NULL AND updated_at <= ?))
                """,
                (now, legacy_cutoff),
            ).fetchone()
            job_counts["stale_running"] = int(stale_row["cnt"]) if stale_row else 0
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
            id, url, platform, shortcode, platform_post_id, author, caption, media_type, media_paths_json,
            tags_json, user_tags_json, ai_summary, suggested_collection, final_collection,
            confidence, fact_check_status, signals_mismatch, unavailable_layers_json,
            analysis_progress_json, status, last_error, reanalysis_in_progress, reanalysis_last_error,
            COALESCE(evidence_revision, 1) AS evidence_revision,
            COALESCE(analysis_evidence_revision, 0) AS analysis_evidence_revision,
            COALESCE(analysis_stale, 0) AS analysis_stale,
            created_at, updated_at, analyzed_at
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
                    "reanalysis_in_progress": bool(row["reanalysis_in_progress"]),
                    "reanalysis_last_error": row["reanalysis_last_error"],
                    "evidence_revision": int(row["evidence_revision"] or 1),
                    "analysis_evidence_revision": int(row["analysis_evidence_revision"] or 0),
                    "analysis_stale": bool(row["analysis_stale"]),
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
        usage_provenance: str = "unknown",
    ) -> None:
        from app.providers.base import normalize_usage_provenance

        now_dt = datetime.now(timezone.utc)
        month_key = now_dt.strftime("%Y-%m")
        day_key = now_dt.strftime("%Y-%m-%d")
        prov = normalize_usage_provenance(usage_provenance)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO usage_ledger (
                    month_key, day_key, provider, model, requests_count, tokens_used, action_type, post_id, usage_provenance, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (month_key, day_key, provider, model, requests_count, tokens_used, action_type, post_id, prov, now_dt.isoformat()),
            )

    def get_monthly_usage(
        self,
        month_key: str | None = None,
        *,
        providers: Sequence[str] | None = None,
    ) -> dict[str, int]:
        if month_key is None:
            month_key = datetime.now(timezone.utc).strftime("%Y-%m")
        if providers is not None:
            cleaned = [str(p).strip().lower() for p in providers if str(p).strip()]
            if not cleaned:
                return {"requests": 0, "tokens": 0}
            placeholders = ",".join("?" for _ in cleaned)
            sql = f"""
                SELECT COALESCE(SUM(requests_count), 0) AS reqs, COALESCE(SUM(tokens_used), 0) AS toks
                FROM usage_ledger
                WHERE month_key = ? AND action_type = 'llm_call' AND LOWER(provider) IN ({placeholders})
            """
            params: list[Any] = [month_key, *cleaned]
        else:
            sql = """
                SELECT COALESCE(SUM(requests_count), 0) AS reqs, COALESCE(SUM(tokens_used), 0) AS toks
                FROM usage_ledger
                WHERE month_key = ? AND action_type = 'llm_call'
            """
            params = [month_key]

        with self.connect() as conn:
            row = conn.execute(sql, params).fetchone()
            return {"requests": int(row["reqs"]), "tokens": int(row["toks"])}

    def get_monthly_usage_by_provider(self, month_key: str | None = None) -> dict[str, Any]:
        if month_key is None:
            month_key = datetime.now(timezone.utc).strftime("%Y-%m")
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    LOWER(provider) AS provider,
                    COALESCE(SUM(requests_count), 0) AS reqs,
                    COALESCE(SUM(tokens_used), 0) AS toks
                FROM usage_ledger
                WHERE month_key = ? AND action_type = 'llm_call'
                GROUP BY LOWER(provider)
                """,
                (month_key,),
            ).fetchall()
        by_provider: dict[str, dict[str, int]] = {}
        total_reqs = 0
        total_toks = 0
        for row in rows:
            pname = str(row["provider"] or "unknown")
            reqs = int(row["reqs"] or 0)
            toks = int(row["toks"] or 0)
            by_provider[pname] = {"requests": reqs, "tokens": toks}
            total_reqs += reqs
            total_toks += toks
        return {
            "month_key": month_key,
            "by_provider": by_provider,
            "total": {"requests": total_reqs, "tokens": total_toks},
        }

    def get_unrecorded_cloud_reservation_usage(
        self,
        month_key: str | None = None,
        *,
        now_iso: str | None = None,
    ) -> dict[str, int]:
        if month_key is None:
            month_key = datetime.now(timezone.utc).strftime("%Y-%m")
        eff_now = now_iso or utc_now_iso()
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(requests_reserved), 0) AS reqs,
                    COALESCE(
                        SUM(
                            CASE
                                WHEN state = 'failed' THEN estimated_input_tokens
                                ELSE estimated_input_tokens + COALESCE(reserved_output_token_allowance, 0)
                            END
                        ),
                        0
                    ) AS toks
                FROM quota_reservations
                WHERE month_key = ?
                  AND LOWER(provider) = 'gemini'
                  AND counted_against_quota = 1
                  AND usage_ledger_recorded = 0
                  AND state IN ('reserved', 'dispatched', 'unknown_outcome', 'failed')
                  AND NOT (state = 'reserved' AND expires_at <= ?)
                """,
                (month_key, eff_now),
            ).fetchone()
            return {"requests": int(row["reqs"] or 0), "tokens": int(row["toks"] or 0)}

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
        usage_provenance: str = "unknown",
    ) -> int:
        from app.providers.base import normalize_usage_provenance

        now = utc_now_iso()
        clean_err = (sanitized_error or "")[:300] or None
        prov = normalize_usage_provenance(usage_provenance)
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO provider_call_events (
                    post_id, operation, provider, model_id, outcome,
                    duration_ms, actual_tokens, estimated_input_tokens,
                    error_category, http_status, retry_after_seconds,
                    used_fallback, sanitized_error, usage_provenance, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    prov,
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
                    COALESCE(SUM(estimated_input_tokens), 0) AS estimated_input_tokens,
                    SUM(CASE WHEN COALESCE(usage_provenance, 'unknown') = 'provider_reported' THEN 1 ELSE 0 END) AS provider_reported_calls,
                    SUM(CASE WHEN COALESCE(usage_provenance, 'unknown') = 'partially_estimated' THEN 1 ELSE 0 END) AS partially_estimated_calls,
                    SUM(CASE WHEN COALESCE(usage_provenance, 'unknown') = 'estimated' THEN 1 ELSE 0 END) AS estimated_calls,
                    SUM(CASE WHEN COALESCE(usage_provenance, 'unknown') = 'unknown' THEN 1 ELSE 0 END) AS unknown_provenance_calls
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
                       retry_after_seconds, used_fallback, sanitized_error,
                       COALESCE(usage_provenance, 'unknown') AS usage_provenance, created_at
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
                "provider_reported_calls": int(r["provider_reported_calls"] or 0),
                "partially_estimated_calls": int(r["partially_estimated_calls"] or 0),
                "estimated_calls": int(r["estimated_calls"] or 0),
                "unknown_provenance_calls": int(r["unknown_provenance_calls"] or 0),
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

    # --- Phase 2B.1 Worker Controls, Provider Suspensions, Leases & Checkpoints ---
    def get_worker_control_state(self) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO worker_control_state (id, analysis_paused, pause_reason, paused_at, updated_at)
                VALUES (1, 0, NULL, NULL, ?)
                """,
                (now,),
            )
            row = conn.execute("SELECT * FROM worker_control_state WHERE id = 1").fetchone()
            return {
                "analysis_paused": bool(row["analysis_paused"]),
                "pause_reason": row["pause_reason"],
                "paused_at": row["paused_at"],
                "updated_at": row["updated_at"],
            }

    def set_analysis_paused(self, paused: bool, reason: str | None = None) -> dict[str, Any]:
        now = utc_now_iso()
        clean_reason = (reason or "").strip() or ("Paused by user from dashboard" if paused else None)
        paused_at = now if paused else None
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO worker_control_state (id, analysis_paused, pause_reason, paused_at, updated_at)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    analysis_paused = excluded.analysis_paused,
                    pause_reason = excluded.pause_reason,
                    paused_at = excluded.paused_at,
                    updated_at = excluded.updated_at
                """,
                (1 if paused else 0, clean_reason if paused else None, paused_at, now),
            )
        return self.get_worker_control_state()

    def upsert_provider_suspension(
        self,
        *,
        provider: str,
        error_category: str,
        reason: str,
        scope: str = "provider",
        model: str = "",
        retry_after_seconds: float | None = None,
        suspended_until: str | None = None,
        requires_manual_action: bool = False,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        clean_reason = (reason or "")[:300]
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO provider_suspensions (
                    provider, scope, model, error_category, reason,
                    retry_after_seconds, suspended_until, requires_manual_action,
                    suspended_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, scope, model) DO UPDATE SET
                    error_category = excluded.error_category,
                    reason = excluded.reason,
                    retry_after_seconds = excluded.retry_after_seconds,
                    suspended_until = excluded.suspended_until,
                    requires_manual_action = excluded.requires_manual_action,
                    suspended_at = excluded.suspended_at,
                    updated_at = excluded.updated_at
                """,
                (
                    provider,
                    scope or "provider",
                    model or "",
                    error_category,
                    clean_reason,
                    retry_after_seconds,
                    suspended_until,
                    1 if requires_manual_action else 0,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM provider_suspensions WHERE provider = ? AND scope = ? AND model = ?",
                (provider, scope or "provider", model or ""),
            ).fetchone()
            return self._row_to_suspension(row)

    def clear_provider_suspension(self, provider: str, *, scope: str | None = None, model: str | None = None) -> int:
        with self.connect() as conn:
            if scope is not None and model is not None:
                cur = conn.execute(
                    "DELETE FROM provider_suspensions WHERE provider = ? AND scope = ? AND model = ?",
                    (provider, scope, model),
                )
            elif scope is not None:
                cur = conn.execute(
                    "DELETE FROM provider_suspensions WHERE provider = ? AND scope = ?",
                    (provider, scope),
                )
            else:
                cur = conn.execute("DELETE FROM provider_suspensions WHERE provider = ?", (provider,))
            return int(cur.rowcount)

    @staticmethod
    def _row_to_suspension(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "provider": row["provider"],
            "scope": row["scope"],
            "model": row["model"] or None,
            "error_category": row["error_category"],
            "reason": row["reason"],
            "retry_after_seconds": row["retry_after_seconds"],
            "suspended_until": row["suspended_until"],
            "requires_manual_action": bool(row["requires_manual_action"]),
            "suspended_at": row["suspended_at"],
            "updated_at": row["updated_at"],
        }

    def list_active_provider_suspensions(
        self,
        now_iso: str | None = None,
        *,
        read_only: bool = False,
    ) -> list[dict[str, Any]]:
        now = now_iso or utc_now_iso()
        with self.connect() as conn:
            if read_only:
                rows = conn.execute(
                    """
                    SELECT * FROM provider_suspensions
                    WHERE requires_manual_action = 1
                       OR suspended_until IS NULL
                       OR suspended_until > ?
                    ORDER BY updated_at DESC
                    """,
                    (now,),
                ).fetchall()
                return [self._row_to_suspension(r) for r in rows]
            conn.execute(
                """
                DELETE FROM provider_suspensions
                WHERE requires_manual_action = 0
                  AND suspended_until IS NOT NULL
                  AND suspended_until <= ?
                """,
                (now,),
            )
            rows = conn.execute(
                "SELECT * FROM provider_suspensions ORDER BY updated_at DESC"
            ).fetchall()
            return [self._row_to_suspension(r) for r in rows]

    def get_blocking_suspension(
        self,
        provider: str,
        model: str | None = None,
        *,
        now_iso: str | None = None,
        read_only: bool = False,
    ) -> dict[str, Any] | None:
        active = self.list_active_provider_suspensions(now_iso=now_iso, read_only=read_only)
        for item in active:
            if item["provider"] != provider:
                continue
            if item["scope"] == "provider":
                return item
            if model and item["model"] == model:
                return item
        return None

    @staticmethod
    def _row_to_model_catalog_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "model_id": row["model_id"],
            "display_name": row["display_name"],
            "provider": row["provider"],
            "supports_text": bool(row["supports_text"]),
            "supports_vision": bool(row["supports_vision"]),
            "supports_structured_json": bool(row["supports_structured_json"]),
            "supported_operations": _json_loads(row["supported_operations_json"], []),
            "context_token_limit": row["context_token_limit"],
            "output_token_limit": row["output_token_limit"],
            "free_tier_eligible": bool(row["free_tier_eligible"]),
            "is_paid_only": bool(row["is_paid_only"]),
            "enabled": bool(row["enabled"]),
            "verified": bool(row["verified"]),
            "quota_pool_id": row["quota_pool_id"],
            "rpm_limit": row["rpm_limit"],
            "tpm_limit": row["tpm_limit"],
            "rpd_limit": row["rpd_limit"],
            "priority_tier": int(row["priority_tier"]),
            "config_source": row["config_source"],
            "verified_at": row["verified_at"],
            "notes": row["notes"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_model_catalog_entries(self, provider: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if provider:
                rows = conn.execute(
                    "SELECT * FROM model_catalog WHERE LOWER(provider) = LOWER(?) ORDER BY priority_tier ASC, model_id ASC",
                    (provider,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM model_catalog ORDER BY priority_tier ASC, model_id ASC"
                ).fetchall()
            return [self._row_to_model_catalog_dict(r) for r in rows]

    def get_model_catalog_entry(self, model_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM model_catalog WHERE model_id = ?", (model_id,)).fetchone()
            return self._row_to_model_catalog_dict(row) if row else None

    def upsert_model_catalog_entry(self, entry_data: dict[str, Any]) -> dict[str, Any]:
        from app.providers.model_catalog import ModelCatalogEntry

        validated = ModelCatalogEntry.from_mapping(
            entry_data,
            default_source=str(entry_data.get("config_source") or "sqlite_catalog"),
        ).to_db_dict()
        now = utc_now_iso()
        model_id = validated["model_id"]
        ops = validated["supported_operations"]
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO model_catalog (
                    model_id, display_name, provider, supports_text, supports_vision,
                    supports_structured_json, supported_operations_json,
                    context_token_limit, output_token_limit, free_tier_eligible,
                    is_paid_only, enabled, verified, quota_pool_id,
                    rpm_limit, tpm_limit, rpd_limit, priority_tier,
                    config_source, verified_at, notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    provider = excluded.provider,
                    supports_text = excluded.supports_text,
                    supports_vision = excluded.supports_vision,
                    supports_structured_json = excluded.supports_structured_json,
                    supported_operations_json = excluded.supported_operations_json,
                    context_token_limit = excluded.context_token_limit,
                    output_token_limit = excluded.output_token_limit,
                    free_tier_eligible = excluded.free_tier_eligible,
                    is_paid_only = excluded.is_paid_only,
                    enabled = excluded.enabled,
                    verified = excluded.verified,
                    quota_pool_id = excluded.quota_pool_id,
                    rpm_limit = excluded.rpm_limit,
                    tpm_limit = excluded.tpm_limit,
                    rpd_limit = excluded.rpd_limit,
                    priority_tier = excluded.priority_tier,
                    config_source = excluded.config_source,
                    verified_at = excluded.verified_at,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (
                    model_id,
                    validated["display_name"],
                    validated["provider"],
                    1 if validated["supports_text"] else 0,
                    1 if validated["supports_vision"] else 0,
                    1 if validated["supports_structured_json"] else 0,
                    _json_dumps(list(ops)),
                    validated["context_token_limit"],
                    validated["output_token_limit"],
                    1 if validated["free_tier_eligible"] else 0,
                    1 if validated["is_paid_only"] else 0,
                    1 if validated["enabled"] else 0,
                    1 if validated["verified"] else 0,
                    validated["quota_pool_id"],
                    validated["rpm_limit"],
                    validated["tpm_limit"],
                    validated["rpd_limit"],
                    int(validated["priority_tier"]),
                    validated["config_source"],
                    validated["verified_at"],
                    validated["notes"],
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM model_catalog WHERE model_id = ?", (model_id,)).fetchone()
            return self._row_to_model_catalog_dict(row)

    def upsert_quota_pool(
        self,
        quota_pool_id: str,
        *,
        provider: str = "gemini",
        project_scope: str = "default",
        rpm_limit: int | None = None,
        tpm_limit: int | None = None,
        rpd_limit: int | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        from app.providers.model_catalog import parse_strict_pool_id, parse_strict_positive_int, parse_strict_provider

        clean_pool = parse_strict_pool_id(quota_pool_id)
        clean_prov = parse_strict_provider(provider)
        clean_proj = (project_scope or "").strip() or "default"
        rpm = parse_strict_positive_int(rpm_limit, field_name="rpm_limit")
        tpm = parse_strict_positive_int(tpm_limit, field_name="tpm_limit")
        rpd = parse_strict_positive_int(rpd_limit, field_name="rpd_limit")
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO quota_pools (
                    quota_pool_id, provider, project_scope, rpm_limit, tpm_limit, rpd_limit, notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(quota_pool_id) DO UPDATE SET
                    provider = excluded.provider,
                    project_scope = excluded.project_scope,
                    rpm_limit = excluded.rpm_limit,
                    tpm_limit = excluded.tpm_limit,
                    rpd_limit = excluded.rpd_limit,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (clean_pool, clean_prov, clean_proj, rpm, tpm, rpd, notes[:300], now, now),
            )
            row = conn.execute("SELECT * FROM quota_pools WHERE quota_pool_id = ?", (clean_pool,)).fetchone()
            return dict(row)

    def get_quota_pool(self, quota_pool_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM quota_pools WHERE quota_pool_id = ?", (quota_pool_id,)).fetchone()
            return dict(row) if row else None

    def list_quota_pools(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM quota_pools ORDER BY quota_pool_id ASC").fetchall()
            return [dict(r) for r in rows]

    def renew_job_lease(
        self,
        job_id: int,
        worker_id: str,
        lease_seconds: int = 300,
        *,
        claim_token: str | None = None,
        claim_generation: int | None = None,
    ) -> bool:
        from datetime import timedelta

        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        lease_expires = (now_dt + timedelta(seconds=max(1, int(lease_seconds)))).isoformat()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                """
                UPDATE analysis_jobs
                SET heartbeat_at = ?, lease_expires_at = ?, updated_at = ?
                WHERE id = ?
                  AND status = 'running'
                  AND worker_id = ?
                  AND ((? IS NULL AND claim_token IS NULL) OR (claim_token IS NOT NULL AND claim_token = ?))
                  AND (? IS NULL OR claim_generation = ?)
                  AND (lease_expires_at IS NULL OR lease_expires_at > ?)
                """,
                (now, lease_expires, now, job_id, worker_id, claim_token, claim_token, claim_generation, claim_generation, now),
            )
            return cur.rowcount > 0

    def _connect_readonly(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path.resolve().as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def list_stale_running_jobs(
        self,
        *,
        now_iso: str | None = None,
        legacy_grace_seconds: int = 300,
        read_only: bool = False,
    ) -> list[dict[str, Any]]:
        from datetime import timedelta

        now_dt = datetime.fromisoformat(now_iso) if now_iso else datetime.now(timezone.utc)
        now = now_dt.isoformat()
        legacy_cutoff = (now_dt - timedelta(seconds=max(1, int(legacy_grace_seconds)))).isoformat()
        ctx = self._connect_readonly() if read_only else self.connect()
        try:
            conn = ctx if read_only else ctx.__enter__()
            job_cols = {r["name"] for r in conn.execute("PRAGMA table_info(analysis_jobs)").fetchall()}
            post_cols = {r["name"] for r in conn.execute("PRAGMA table_info(posts)").fetchall()}
            reanal_col = (
                "p.reanalysis_in_progress"
                if "reanalysis_in_progress" in post_cols
                else "0"
            )
            if "lease_expires_at" in job_cols:
                rows = conn.execute(
                    f"""
                    SELECT j.*, p.status AS post_status, {reanal_col} AS post_reanalysis_in_progress
                    FROM analysis_jobs j
                    LEFT JOIN posts p ON p.id = j.post_id
                    WHERE j.status = 'running'
                      AND ((j.lease_expires_at IS NOT NULL AND j.lease_expires_at <= ?)
                           OR (j.lease_expires_at IS NULL AND j.updated_at <= ?))
                    ORDER BY j.id ASC
                    """,
                    (now, legacy_cutoff),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT j.*, p.status AS post_status, {reanal_col} AS post_reanalysis_in_progress
                    FROM analysis_jobs j
                    LEFT JOIN posts p ON p.id = j.post_id
                    WHERE j.status = 'running'
                      AND j.updated_at <= ?
                    ORDER BY j.id ASC
                    """,
                    (legacy_cutoff,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            if read_only:
                ctx.close()
            else:
                ctx.__exit__(None, None, None)

    def recover_stale_running_jobs(
        self,
        *,
        now_iso: str | None = None,
        legacy_grace_seconds: int = 300,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        stale = self.list_stale_running_jobs(now_iso=now_iso, legacy_grace_seconds=legacy_grace_seconds)
        if dry_run or not stale:
            return {
                "dry_run": dry_run,
                "stale_running_count": len(stale),
                "recovered_count": 0 if dry_run else len(stale),
                "jobs": stale,
            }

        now_dt = datetime.fromisoformat(now_iso) if now_iso else datetime.now(timezone.utc)
        now = now_dt.isoformat()
        legacy_cutoff = (now_dt - timedelta(seconds=max(1, int(legacy_grace_seconds)))).isoformat()
        recovered_ids: list[int] = []
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for item in stale:
                job_id = int(item["id"])
                post_id = item["post_id"]
                expected_token = str(item.get("claim_token") or "")
                expected_gen = int(item.get("claim_generation") or 0)
                cur = conn.execute(
                    """
                    UPDATE analysis_jobs
                    SET status = 'retry_wait',
                        attempts = MAX(0, attempts - 1),
                        next_run_at = ?,
                        last_error = 'Recovered stale interrupted running job lease.',
                        last_error_category = 'interrupted_lease',
                        worker_id = NULL,
                        claim_token = NULL,
                        lease_expires_at = NULL,
                        heartbeat_at = NULL,
                        updated_at = ?
                    WHERE id = ?
                      AND status = 'running'
                      AND COALESCE(claim_token, '') = ?
                      AND COALESCE(claim_generation, 0) = ?
                      AND ((lease_expires_at IS NOT NULL AND lease_expires_at <= ?)
                           OR (lease_expires_at IS NULL AND updated_at <= ?))
                    """,
                    (now, now, job_id, expected_token, expected_gen, now, legacy_cutoff),
                )
                if cur.rowcount > 0:
                    recovered_ids.append(job_id)
                    conn.execute(
                        """
                        UPDATE posts
                        SET status = CASE
                                WHEN status = 'analyzing' AND COALESCE(reanalysis_in_progress, 0) = 0 THEN 'pending_analysis'
                                ELSE status
                            END,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (now, post_id),
                    )
        return {
            "dry_run": False,
            "stale_running_count": len(stale),
            "recovered_count": len(recovered_ids),
            "recovered_job_ids": recovered_ids,
            "jobs": stale,
        }

    def get_recovery_dry_run_report(
        self,
        *,
        legacy_grace_seconds: int = 300,
        read_only: bool = False,
    ) -> dict[str, Any]:
        stale = self.list_stale_running_jobs(
            legacy_grace_seconds=legacy_grace_seconds,
            read_only=read_only,
        )
        ctx = self._connect_readonly() if read_only else self.connect()
        try:
            conn = ctx if read_only else ctx.__enter__()
            job_cols = {r["name"] for r in conn.execute("PRAGMA table_info(analysis_jobs)").fetchall()}
            def_col = "j.deferrals_count" if "deferrals_count" in job_cols else "0 AS deferrals_count"
            cat_col = "j.last_error_category" if "last_error_category" in job_cols else "NULL AS last_error_category"
            def_reason_col = "j.deferred_reason" if "deferred_reason" in job_cols else "NULL AS deferred_reason"
            failed_rows = conn.execute(
                f"""
                SELECT j.id, j.post_id, j.job_type, j.attempts, j.max_attempts,
                       {def_col}, j.last_error, {cat_col}, j.updated_at,
                       p.status AS post_status, p.url
                FROM analysis_jobs j
                LEFT JOIN posts p ON p.id = j.post_id
                WHERE j.status = 'failed'
                ORDER BY j.id ASC
                """
            ).fetchall()
            retry_rows = conn.execute(
                f"""
                SELECT j.id, j.post_id, j.attempts, {def_col}, {def_reason_col},
                       j.next_run_at, {cat_col}
                FROM analysis_jobs j
                WHERE j.status = 'retry_wait'
                ORDER BY j.id ASC
                """
            ).fetchall()
            active_dups = conn.execute(
                """
                SELECT post_id, COUNT(*) AS cnt
                FROM analysis_jobs
                WHERE status IN ('queued', 'retry_wait', 'running')
                GROUP BY post_id
                HAVING COUNT(*) > 1
                """
            ).fetchall()
            queued_cnt_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM analysis_jobs WHERE status = 'queued'"
            ).fetchone()
        finally:
            if read_only:
                ctx.close()
            else:
                ctx.__exit__(None, None, None)

        recoverable_failed = []
        permanent_failed = []
        for row in failed_rows:
            d = dict(row)
            err_l = (d.get("last_error") or "").lower()
            cat = (d.get("last_error_category") or "").lower()
            if (
                cat in ("daily_quota_exhausted", "quota_exhausted", "rate_limit", "service_overload", "timeout_or_network", "auth_error", "billing_or_permission")
                or "429" in err_l
                or "quota" in err_l
                or "rate limit" in err_l
            ):
                recoverable_failed.append(d)
            else:
                permanent_failed.append(d)

        return {
            "dry_run": True,
            "queued_count": int(queued_cnt_row["cnt"]) if queued_cnt_row else 0,
            "stale_running_jobs": stale,
            "stale_running_count": len(stale),
            "recoverable_failed_count": len(recoverable_failed),
            "permanent_failed_count": len(permanent_failed),
            "retry_wait_count": len(retry_rows),
            "duplicate_active_post_jobs": [dict(r) for r in active_dups],
            "recoverable_failed_sample": recoverable_failed[:20],
        }

    def get_post_jobs(self, post_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM analysis_jobs
                WHERE post_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (post_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_stage_checkpoints(self, post_id: str) -> dict[str, dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_stage_checkpoints WHERE post_id = ?",
                (post_id,),
            ).fetchall()
            out: dict[str, dict[str, Any]] = {}
            for r in rows:
                out[r["stage_key"]] = {
                    "post_id": r["post_id"],
                    "stage_key": r["stage_key"],
                    "input_fingerprint": r["input_fingerprint"],
                    "config_fingerprint": r["config_fingerprint"],
                    "algorithm_version": r["algorithm_version"],
                    "status": r["status"],
                    "output": _json_loads(r["output_json"], {}),
                    "artifact_refs": _json_loads(r["artifact_refs_json"], []),
                    "provider": r["provider"],
                    "model": r["model"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
            return out

    def upsert_stage_checkpoint(
        self,
        *,
        post_id: str,
        stage_key: str,
        input_fingerprint: str,
        config_fingerprint: str,
        algorithm_version: str,
        status: str,
        output: Any,
        artifact_refs: list[str] | None = None,
        provider: str | None = None,
        model: str | None = None,
        job_lease: JobLeaseContext | dict[str, Any] | None = None,
        expected_privacy_revision: int | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            if job_lease is not None or expected_privacy_revision is not None:
                conn.execute("BEGIN IMMEDIATE")
                if job_lease is not None and not self._verify_job_lease_conn(conn, job_lease, now_iso=now):
                    raise StaleLeaseError(
                        f"Stale or expired lease blocked checkpoint commit ({stage_key}) for post {post_id}"
                    )
                if expected_privacy_revision is not None:
                    p_row = conn.execute(
                        "SELECT COALESCE(privacy_revision, 1) AS privacy_revision FROM posts WHERE id = ?",
                        (post_id,),
                    ).fetchone()
                    if p_row is not None and int(p_row["privacy_revision"] or 1) != expected_privacy_revision:
                        raise PrivacyRevokedMidRunError(
                            f"Privacy revision changed ({expected_privacy_revision} -> {int(p_row['privacy_revision'] or 1)}) before committing checkpoint {stage_key}.",
                            post_id=post_id,
                            operation=f"checkpoint:{stage_key}",
                            reason="privacy_revision_changed",
                        )
            conn.execute(
                """
                INSERT INTO analysis_stage_checkpoints (
                    post_id, stage_key, input_fingerprint, config_fingerprint,
                    algorithm_version, status, output_json, artifact_refs_json,
                    provider, model, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(post_id, stage_key) DO UPDATE SET
                    input_fingerprint = excluded.input_fingerprint,
                    config_fingerprint = excluded.config_fingerprint,
                    algorithm_version = excluded.algorithm_version,
                    status = excluded.status,
                    output_json = excluded.output_json,
                    artifact_refs_json = excluded.artifact_refs_json,
                    provider = excluded.provider,
                    model = excluded.model,
                    updated_at = excluded.updated_at
                """,
                (
                    post_id,
                    stage_key,
                    input_fingerprint,
                    config_fingerprint,
                    algorithm_version,
                    status,
                    _json_dumps(output),
                    _json_dumps(artifact_refs or []),
                    provider,
                    model,
                    now,
                    now,
                ),
            )
        return self.get_stage_checkpoints(post_id)[stage_key]

    def delete_stage_checkpoints(self, post_id: str, stage_keys: list[str] | None = None) -> None:
        with self.connect() as conn:
            if stage_keys is None:
                conn.execute("DELETE FROM analysis_stage_checkpoints WHERE post_id = ?", (post_id,))
            elif stage_keys:
                placeholders = ",".join("?" for _ in stage_keys)
                conn.execute(
                    f"DELETE FROM analysis_stage_checkpoints WHERE post_id = ? AND stage_key IN ({placeholders})",
                    [post_id, *stage_keys],
                )

    def upsert_media_asset(
        self,
        *,
        post_id: str,
        asset_index: int,
        kind: str,
        source_url: str,
        canonical_url_hash: str,
        sha256: str,
        mime_type: str | None,
        size_bytes: int,
        local_path: str,
        validated: bool = True,
    ) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO media_assets (
                    post_id, asset_index, kind, source_url, canonical_url_hash,
                    sha256, mime_type, size_bytes, local_path, validated, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(post_id, asset_index, sha256) DO UPDATE SET
                    kind = excluded.kind,
                    source_url = excluded.source_url,
                    canonical_url_hash = excluded.canonical_url_hash,
                    mime_type = excluded.mime_type,
                    size_bytes = excluded.size_bytes,
                    local_path = excluded.local_path,
                    validated = excluded.validated,
                    updated_at = excluded.updated_at
                """,
                (
                    post_id,
                    asset_index,
                    kind,
                    source_url,
                    canonical_url_hash,
                    sha256,
                    mime_type,
                    max(0, int(size_bytes)),
                    local_path,
                    1 if validated else 0,
                    now,
                    now,
                ),
            )

    def list_media_assets(self, post_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM media_assets WHERE post_id = ? ORDER BY asset_index ASC, updated_at DESC",
                (post_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _build_analysis_snapshot_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "status": row["status"],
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
            "analyzed_at": row["analyzed_at"],
        }

    def _begin_reanalysis_snapshot_conn(
        self,
        conn: sqlite3.Connection,
        post_id: str,
        *,
        now: str,
        progress: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
        if not row:
            return None
        has_prior = bool(
            row["status"] in ("analyzed", "needs_review")
            or (row["ai_summary"] and row["analyzed_at"])
        )
        snapshot_json = row["previous_analysis_json"]
        if has_prior and not snapshot_json:
            snapshot_json = _json_dumps(self._build_analysis_snapshot_dict(row))

        conn.execute(
            """
            UPDATE posts
            SET previous_analysis_json = COALESCE(?, previous_analysis_json),
                reanalysis_in_progress = 1,
                reanalysis_last_error = NULL,
                status = CASE WHEN ? IS NOT NULL THEN status ELSE 'pending_analysis' END,
                analysis_progress_json = COALESCE(?, analysis_progress_json),
                updated_at = ?
            WHERE id = ?
            """,
            (snapshot_json, snapshot_json, _json_dumps(progress) if progress is not None else None, now, post_id),
        )
        updated = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
        return self.row_to_post_dict(updated) if updated else None

    def begin_reanalysis_snapshot(
        self,
        post_id: str,
        *,
        progress: dict[str, Any] | None = None,
        job_lease: JobLeaseContext | dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.connect() as conn:
            if job_lease is not None:
                conn.execute("BEGIN IMMEDIATE")
                if not self._verify_job_lease_conn(conn, job_lease, now_iso=now):
                    raise StaleLeaseError(f"Stale or expired lease blocked begin_reanalysis_snapshot for post {post_id}")
            return self._begin_reanalysis_snapshot_conn(conn, post_id, now=now, progress=progress)

    def publish_analysis_atomically(
        self,
        post_id: str,
        analysis_fields: dict[str, Any],
        *,
        expected_edit_revision: int | None = None,
        expected_evidence_revision: int | None = None,
        expected_privacy_revision: int | None = None,
        expected_similar_dependencies: Sequence[dict[str, Any]] | None = None,
        job_lease: JobLeaseContext | dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, bool]:
        """
        Atomically publishes analysis outputs while NEVER overwriting user-owned fields
        (`user_note`, `user_reason`, `user_tags_json`, `final_collection`, `move_confirmed`, `moved_at`),
        and preventing outdated analysis from presenting as current when evidence or privacy changed mid-run.
        Returns (updated_post, user_edited_concurrently).
        """
        user_owned_keys = {
            "user_note",
            "user_reason",
            "user_tags",
            "user_tags_json",
            "final_collection",
            "move_confirmed",
            "moved_at",
            "edit_revision",
            "evidence_revision",
            "analysis_evidence_revision",
            "analysis_stale",
            "privacy_is_private",
            "privacy_sensitive_media",
            "privacy_source",
            "privacy_revision",
            "analysis_privacy_revision",
        }
        json_map = {
            "media_paths": "media_paths_json",
            "visual_descriptions": "visual_descriptions_json",
            "tags": "tags_json",
            "claims": "claims_json",
            "fact_check_results": "fact_check_json",
            "unavailable_layers": "unavailable_layers_json",
            "analysis_progress": "analysis_progress_json",
            "embedding": "embedding_json",
        }
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if job_lease is not None and not self._verify_job_lease_conn(conn, job_lease, now_iso=now):
                raise StaleLeaseError(f"Stale or expired lease blocked publish_analysis_atomically for post {post_id}")
            row = conn.execute(
                """
                SELECT edit_revision,
                       COALESCE(evidence_revision, 1) AS evidence_revision,
                       COALESCE(privacy_revision, 1) AS privacy_revision,
                       COALESCE(privacy_is_private, 0) AS privacy_is_private,
                       previous_analysis_json, status, ai_summary, analyzed_at
                FROM posts WHERE id = ?
                """,
                (post_id,),
            ).fetchone()
            if not row:
                return None, False

            if expected_similar_dependencies:
                dep_pol = OutboundPrivacyPolicy()
                for dep in expected_similar_dependencies:
                    if not isinstance(dep, dict):
                        continue
                    dep_id = str(dep.get("post_id") or "").strip()
                    if not dep_id:
                        continue
                    sp_row = conn.execute("SELECT * FROM posts WHERE id = ?", (dep_id,)).fetchone()
                    if sp_row is None:
                        raise DependencyPrivacyRevokedError(
                            f"Similar post dependency {dep_id} missing prior to final publication.",
                            post_id=post_id,
                            dependency_post_id=dep_id,
                            operation="final_publication",
                            reason="similar_post_missing",
                        )
                    sp_dict = self.row_to_post_dict(sp_row, include_history=False)
                    if _is_similar_post_restricted_for_cloud(sp_dict, policy=dep_pol):
                        raise DependencyPrivacyRevokedError(
                            f"Similar post dependency {dep_id} became restricted prior to final publication.",
                            post_id=post_id,
                            dependency_post_id=dep_id,
                            operation="final_publication",
                            reason="similar_post_restricted",
                        )
                    if dep.get("privacy_revision") is not None and int(sp_dict.get("privacy_revision") or 1) != int(dep["privacy_revision"]):
                        raise DependencyPrivacyRevokedError(
                            f"Similar post dependency {dep_id} privacy revision changed prior to final publication.",
                            post_id=post_id,
                            dependency_post_id=dep_id,
                            operation="final_publication",
                            reason="similar_post_privacy_changed",
                        )
                    if dep.get("evidence_revision") is not None and int(sp_dict.get("evidence_revision") or 1) != int(dep["evidence_revision"]):
                        raise DependencyPrivacyRevokedError(
                            f"Similar post dependency {dep_id} evidence revision changed prior to final publication.",
                            post_id=post_id,
                            dependency_post_id=dep_id,
                            operation="final_publication",
                            reason="similar_post_evidence_changed",
                        )

            current_rev = int(row["edit_revision"] or 0)
            concurrent_edit = expected_edit_revision is not None and current_rev != expected_edit_revision
            current_ev_rev = int(row["evidence_revision"] or 1)
            current_priv_rev = int(row["privacy_revision"] or 1)
            stale_evidence_mid_run = expected_evidence_revision is not None and current_ev_rev != expected_evidence_revision
            stale_privacy_mid_run = expected_privacy_revision is not None and current_priv_rev != expected_privacy_revision

            if stale_evidence_mid_run or stale_privacy_mid_run:
                # Material evidence or privacy changed while this run was executing: NEVER mark stale output current!
                conn.execute(
                    """
                    UPDATE analysis_jobs
                    SET followup_requested = 1, updated_at = ?
                    WHERE post_id = ? AND status = 'running'
                    """,
                    (now, post_id),
                )
                has_prior = bool(row["previous_analysis_json"]) or (
                    row["status"] in ("analyzed", "needs_review") and bool(row["ai_summary"]) and bool(row["analyzed_at"])
                )
                if stale_privacy_mid_run and bool(row["privacy_is_private"]):
                    non_current_status = "needs_review" if not has_prior else row["status"]
                else:
                    non_current_status = row["status"] if has_prior else "pending_analysis"
                conn.execute(
                    """
                    UPDATE posts
                    SET analysis_evidence_revision = ?,
                        analysis_stale = 1,
                        reanalysis_in_progress = 1,
                        reanalysis_last_error = NULL,
                        status = ?,
                        analysis_progress_json = COALESCE(?, analysis_progress_json),
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        int(expected_evidence_revision if expected_evidence_revision is not None else current_ev_rev),
                        non_current_status,
                        _json_dumps(analysis_fields["analysis_progress"]) if "analysis_progress" in analysis_fields else None,
                        now,
                        post_id,
                    ),
                )
                updated = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
                return (self.row_to_post_dict(updated) if updated else None), concurrent_edit

            analyzed_rev = int(expected_evidence_revision) if expected_evidence_revision is not None else current_ev_rev
            assignments: list[str] = [
                "previous_analysis_json = NULL",
                "reanalysis_in_progress = 0",
                "reanalysis_last_error = NULL",
                "last_error = NULL",
                "analysis_stale = 0",
                "analysis_evidence_revision = ?",
                "analysis_privacy_revision = ?",
            ]
            values: list[Any] = [analyzed_rev, current_priv_rev]
            for k, v in analysis_fields.items():
                if k in user_owned_keys:
                    continue
                if k in json_map:
                    assignments.append(f"{json_map[k]} = ?")
                    values.append(_json_dumps(v) if v is not None else None)
                elif k == "signals_mismatch":
                    assignments.append("signals_mismatch = ?")
                    values.append(1 if v else 0)
                else:
                    assignments.append(f"{k} = ?")
                    values.append(v)

            assignments.append("updated_at = ?")
            values.append(now)
            values.append(post_id)

            conn.execute(f"UPDATE posts SET {', '.join(assignments)} WHERE id = ?", values)
            updated = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return (self.row_to_post_dict(updated) if updated else None), concurrent_edit

    def preserve_previous_analysis_on_failure(
        self,
        post_id: str,
        error_msg: str,
        *,
        final_failure: bool = False,
        progress: dict[str, Any] | None = None,
        job_lease: JobLeaseContext | dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.connect() as conn:
            if job_lease is not None:
                conn.execute("BEGIN IMMEDIATE")
                if not self._verify_job_lease_conn(conn, job_lease, now_iso=now):
                    raise StaleLeaseError(
                        f"Stale or expired lease blocked preserve_previous_analysis_on_failure for post {post_id}"
                    )
            row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            if not row:
                return None
            prev = _json_loads(row["previous_analysis_json"], None)
            if prev and isinstance(prev, dict):
                restored_status = prev.get("status") if prev.get("status") in ("analyzed", "needs_review") else "analyzed"
                conn.execute(
                    """
                    UPDATE posts
                    SET status = ?,
                        reanalysis_in_progress = ?,
                        reanalysis_last_error = ?,
                        last_error = NULL,
                        analysis_progress_json = COALESCE(?, analysis_progress_json),
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        restored_status,
                        0 if final_failure else 1,
                        error_msg,
                        _json_dumps(progress) if progress is not None else None,
                        now,
                        post_id,
                    ),
                )
            else:
                new_status = "failed" if final_failure else "pending_analysis"
                conn.execute(
                    """
                    UPDATE posts
                    SET status = ?,
                        last_error = ?,
                        reanalysis_in_progress = 0,
                        analysis_progress_json = COALESCE(?, analysis_progress_json),
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_status,
                        error_msg,
                        _json_dumps(progress) if progress is not None else None,
                        now,
                        post_id,
                    ),
                )
            updated = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return self.row_to_post_dict(updated) if updated else None

    def record_privacy_revoked_state(
        self,
        post_id: str,
        *,
        reason: str,
        unavailable_layers: Sequence[str] = (),
        progress: dict[str, Any] | None = None,
        job_lease: JobLeaseContext | dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """
        Records an honest privacy-restricted state after mid-run privacy escalation/revocation.
        - Discards pending/stale cloud results without overwriting prior valid local evidence/notes.
        - Deletes incompatible external checkpoints while retaining local OCR/audio extraction.
        """
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if job_lease is not None and not self._verify_job_lease_conn(conn, job_lease, now_iso=now):
                raise StaleLeaseError(f"Stale or expired lease blocked record_privacy_revoked_state for post {post_id}")
            row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            if not row:
                return None

            row_keys = set(row.keys())
            existing_unavail = _json_loads(row["unavailable_layers_json"], [])
            merged_unavail = list(existing_unavail)
            for layer in unavailable_layers:
                if layer and layer not in merged_unavail:
                    merged_unavail.append(layer)
            if "cloud_privacy_restricted" not in merged_unavail:
                merged_unavail.append("cloud_privacy_restricted")

            conn.execute(
                "DELETE FROM analysis_stage_checkpoints WHERE post_id = ? AND stage_key IN ('vision', 'reconcile', 'factcheck')",
                (post_id,),
            )

            cur_priv_rev = int(row["privacy_revision"] or 1) if "privacy_revision" in row_keys else 1
            cur_ev_rev = int(row["evidence_revision"] or 1) if "evidence_revision" in row_keys else 1
            cur_summary = str(row["ai_summary"] or "").strip()
            notice = "[Privacy-restricted — post restricted mid-run; stale cloud results withheld]"
            new_summary = cur_summary if cur_summary else notice

            conn.execute(
                """
                UPDATE posts
                SET status = 'needs_review',
                    ai_summary = ?,
                    unavailable_layers_json = ?,
                    reanalysis_in_progress = 0,
                    reanalysis_last_error = NULL,
                    last_error = ?,
                    analysis_stale = 0,
                    analysis_evidence_revision = ?,
                    analysis_privacy_revision = ?,
                    analysis_progress_json = COALESCE(?, analysis_progress_json),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    new_summary,
                    _json_dumps(merged_unavail),
                    f"Privacy restriction enforced ({reason}).",
                    cur_ev_rev,
                    cur_priv_rev,
                    _json_dumps(progress) if progress is not None else None,
                    now,
                    post_id,
                ),
            )
            conn.execute(
                "UPDATE analysis_jobs SET followup_requested = 0, updated_at = ? WHERE post_id = ? AND status = 'running'",
                (now, post_id),
            )
            updated = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return self.row_to_post_dict(updated) if updated else None

    def record_stale_evidence_abort(
        self,
        post_id: str,
        *,
        expected_evidence_revision: int | None = None,
        progress: dict[str, Any] | None = None,
        job_lease: JobLeaseContext | dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """
        Records a clean mid-run abort when material post evidence changed before outbound dispatch.
        Preserves prior valid analysis (if any), marks analysis stale for follow-up refresh,
        and leaves zero failed error messages.
        """
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if job_lease is not None and not self._verify_job_lease_conn(conn, job_lease, now_iso=now):
                raise StaleLeaseError(f"Stale or expired lease blocked record_stale_evidence_abort for post {post_id}")
            row = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            if not row:
                return None
            has_prior = bool(row["previous_analysis_json"]) or (
                row["status"] in ("analyzed", "needs_review") and bool(row["ai_summary"]) and bool(row["analyzed_at"])
            )
            non_current_status = row["status"] if has_prior else "pending_analysis"
            conn.execute(
                "DELETE FROM analysis_stage_checkpoints WHERE post_id = ? AND stage_key IN ('reconcile', 'collection', 'factcheck')",
                (post_id,),
            )
            conn.execute(
                """
                UPDATE analysis_jobs
                SET followup_requested = 1, updated_at = ?
                WHERE post_id = ? AND status = 'running'
                """,
                (now, post_id),
            )
            conn.execute(
                """
                UPDATE posts
                SET status = ?,
                    analysis_stale = 1,
                    reanalysis_in_progress = 1,
                    reanalysis_last_error = NULL,
                    last_error = NULL,
                    analysis_evidence_revision = COALESCE(?, analysis_evidence_revision),
                    analysis_progress_json = COALESCE(?, analysis_progress_json),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    non_current_status,
                    int(expected_evidence_revision) if expected_evidence_revision is not None else None,
                    _json_dumps(progress) if progress is not None else None,
                    now,
                    post_id,
                ),
            )
            updated = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
            return self.row_to_post_dict(updated) if updated else None
