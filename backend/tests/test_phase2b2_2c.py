from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import httpx
import pytest

from app.config import Settings
from app.db import Database
from app.providers.base import RateLimitError
from app.providers.gemini import GeminiProvider
from app.providers.model_catalog import ModelCatalogEntry
from app.providers.quota_ledger import TransactionalQuotaLedger
from app.providers.router import ProviderRouter

REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = REPO_ROOT / "backend" / "app" / "dashboard"


def _seed_model(db: Database, model_id: str, *, quota_pool_id: str, priority_tier: int) -> None:
    db.upsert_model_catalog_entry(
        ModelCatalogEntry(
            model_id=model_id,
            display_name=model_id,
            provider="gemini",
            supports_text=True,
            supports_vision=True,
            supports_structured_json=True,
            context_token_limit=1_048_576,
            output_token_limit=65_536,
            free_tier_eligible=True,
            verified=True,
            quota_pool_id=quota_pool_id,
            rpm_limit=10,
            tpm_limit=50_000,
            rpd_limit=100,
            priority_tier=priority_tier,
            config_source="user_verified",
            verified_at="2026-12-20T00:00:00+00:00",
        ).to_db_dict()
    )


def test_unidentified_empty_malformed_and_multi_detail_quota_violations(tmp_path: Path):
    fixed_now = datetime.now(timezone.utc)

    stop_cases: list[tuple[str, list[dict]]] = [
        (
            "permodel_then_description_only",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {"quotaId": "GenerateRequestsPerMinutePerModel"},
                        {"description": "SENSITIVE_RAW_VIOLATION_DESC"},
                    ],
                }
            ],
        ),
        (
            "description_only_then_permodel",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {"description": "SENSITIVE_RAW_VIOLATION_DESC"},
                        {"quotaId": "GenerateRequestsPerMinutePerModel"},
                    ],
                }
            ],
        ),
        (
            "empty_violations_list",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [],
                }
            ],
        ),
        (
            "malformed_violation_entry",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": ["not-a-dict", {"quotaId": "GenerateRequestsPerMinutePerModel"}],
                }
            ],
        ),
        (
            "multi_quotafailure_permodel_then_desc_only",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": "GenerateRequestsPerMinutePerModel"}],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"description": "SENSITIVE_SECOND_DETAIL"}],
                },
            ],
        ),
        (
            "multi_quotafailure_permodel_then_empty",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": "GenerateRequestsPerMinutePerModel"}],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [],
                },
            ],
        ),
        (
            "multi_quotafailure_permodel_then_perproject",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": "GenerateRequestsPerMinutePerModel"}],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": "GenerateRequestsPerMinutePerProject"}],
                },
            ],
        ),
        (
            "list_valued_quota_id_permodel",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": ["GenerateRequestsPerMinutePerModel"]}],
                }
            ],
        ),
        (
            "object_valued_quota_metric_permodel",
            [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaMetric": {"name": "GenerateRequestsPerMinutePerModel"}}],
                }
            ],
        ),
    ]

    for label, details_payload in stop_cases:
        db_file = tmp_path / f"{label}.db"
        db = Database(db_file)
        db.init_schema()
        db.upsert_quota_pool("gemini:p1", rpm_limit=10, rpd_limit=50)
        db.upsert_quota_pool("gemini:p2", rpm_limit=10, rpd_limit=50)
        _seed_model(db, "gemini-2.5-flash-lite", quota_pool_id="gemini:p1", priority_tier=10)
        _seed_model(db, "gemini-2.5-flash", quota_pool_id="gemini:p2", priority_tier=20)

        calls: list[str] = []

        def _transport(
            req: httpx.Request,
            dp: list[dict] = details_payload,
            cl: list[str] = calls,
        ) -> httpx.Response:
            cl.append(str(req.url))
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "Quota limit hit",
                        "details": dp,
                    }
                },
            )

        settings = Settings(
            db_path=str(db_file),
            gemini_api_key="test-key",
            llm_provider="gemini",
            gemini_adaptive_routing_enabled=True,
        )
        gp = GeminiProvider(
            api_key="test-key",
            model="gemini-2.5-flash",
            client=httpx.Client(transport=httpx.MockTransport(_transport)),
        )
        router = ProviderRouter(settings, db, gemini=gp, clock=lambda: fixed_now)
        with pytest.raises(RateLimitError):
            router.generate("private request content", operation="reconciliation")
        assert len(calls) == 1, f"{label}: expected 1 HTTP attempt, got {len(calls)}"

        cds = TransactionalQuotaLedger(db, settings, clock=lambda: fixed_now).list_active_cooldowns(read_only=True)
        assert len(cds) == 1
        assert cds[0]["scope"] == "provider", f"{label}: expected provider cooldown, got {cds[0]['scope']}"
        assert "SENSITIVE_RAW_VIOLATION_DESC" not in (cds[0]["reason"] or "")
        assert "SENSITIVE_SECOND_DETAIL" not in (cds[0]["reason"] or "")
        assert "SENSITIVE_RAW_VIOLATION_DESC" not in (cds[0]["quota_metric"] or "")

    # Positive control: explicitly isolated PerModel only across independent pools STILL falls back (2 attempts)
    db_ok_file = tmp_path / "isolated_ok.db"
    db_ok = Database(db_ok_file)
    db_ok.init_schema()
    db_ok.upsert_quota_pool("gemini:p1", rpm_limit=10, rpd_limit=50)
    db_ok.upsert_quota_pool("gemini:p2", rpm_limit=10, rpd_limit=50)
    _seed_model(db_ok, "gemini-2.5-flash-lite", quota_pool_id="gemini:p1", priority_tier=10)
    _seed_model(db_ok, "gemini-2.5-flash", quota_pool_id="gemini:p2", priority_tier=20)
    ok_calls: list[str] = []

    def _ok_transport(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        ok_calls.append(url)
        if "gemini-2.5-flash-lite" in url:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "PerModel limit",
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [{"quotaId": "GenerateRequestsPerMinutePerModel"}],
                            }
                        ],
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "fallback ok"}]}}],
                "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 4, "totalTokenCount": 12},
            },
        )

    s_ok = Settings(
        db_path=str(db_ok_file),
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
    )
    gp_ok = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(_ok_transport)),
    )
    resp = ProviderRouter(s_ok, db_ok, gemini=gp_ok, clock=lambda: fixed_now).generate(
        "isolated fallback", operation="reconciliation"
    )
    assert resp.model == "gemini-2.5-flash"
    assert len(ok_calls) == 2


def test_dashboard_token_provenance_labels_node() -> None:
    node_script = rf"""
const assert = require("node:assert/strict");
const {{ createDashboardController }} = require({json.dumps(str(DASHBOARD_DIR / "dashboard.js"))});

function makeElement(tag) {{
  const el = {{
    tagName: tag.toUpperCase(),
    children: [],
    attributes: {{}},
    className: "",
    style: {{}},
    hidden: false,
    disabled: false,
    value: "",
    listeners: {{}},
    _text: "",
    classList: {{
      _set: new Set(),
      add(...xs) {{ xs.forEach(x => this._set.add(x)); el.className = Array.from(this._set).join(" "); }},
      remove(...xs) {{ xs.forEach(x => this._set.delete(x)); el.className = Array.from(this._set).join(" "); }},
      toggle(x, force) {{
        if (force === undefined) force = !this._set.has(x);
        if (force) this._set.add(x); else this._set.delete(x);
        el.className = Array.from(this._set).join(" ");
      }},
    }},
    setAttribute(k, v) {{ this.attributes[k] = String(v); }},
    getAttribute(k) {{ return this.attributes[k] ?? null; }},
    appendChild(c) {{ this.children.push(c); return c; }},
    addEventListener(evt, fn) {{ (this.listeners[evt] ||= []).push(fn); }},
    querySelectorAll() {{ return []; }},
  }};
  Object.defineProperty(el, "textContent", {{
    get() {{
      if (this.children.length === 0) return this._text;
      return this._text + this.children.map(c => c.textContent).join(" ");
    }},
    set(v) {{
      this._text = String(v ?? "");
      this.children = [];
    }},
  }});
  return el;
}}

const ids = [
  "connection-badge", "last-refresh-label", "refresh-btn", "logout-btn",
  "offline-banner", "offline-banner-text", "auth-panel", "auth-form",
  "token-input", "auth-error", "dashboard-workspace",
  "view-overview", "view-posts", "view-queue", "view-inspector",
  "overview-loading", "overview-post-cards", "queue-health-grid",
  "system-health-pill", "system-runtime-grid", "budget-pill",
  "budget-alert", "budget-req-label", "budget-tok-label", "budget-req-bar",
  "budget-tok-bar", "budget-meta-grid", "recent-posts-list",
  "recent-jobs-list", "recent-failures-list", "provider-mode-pill",
  "cooldown-alert", "provider-config-grid", "provider-limits-note",
  "provider-limits-grid", "provider-health-grid", "provider-models-table",
  "provider-events-table", "adaptive-routing-pill", "adaptive-routing-disclaimer",
  "adaptive-routing-summary-grid", "adaptive-catalog-table",
];
const elements = Object.fromEntries(ids.map(id => [id, makeElement("div")]));
const fakeDoc = {{
  hidden: false,
  body: makeElement("body"),
  createElement: makeElement,
  getElementById: (id) => elements[id] || null,
  querySelectorAll: () => [],
  addEventListener: () => {{}},
}};
const mem = new Map([["saved_posts_dashboard_token", "tok"]]);
const fakeSession = {{
  getItem: (k) => mem.get(k) ?? null,
  setItem: (k, v) => mem.set(k, String(v)),
  removeItem: (k) => mem.delete(k),
}};
const fakeWin = {{ setInterval: () => 1, clearInterval: () => {{}}, setTimeout: () => 2, clearTimeout: () => {{}} }};

const controller = createDashboardController({{
  window: fakeWin,
  document: fakeDoc,
  sessionStorage: fakeSession,
  URL: {{ createObjectURL: () => "blob:fake", revokeObjectURL: () => {{}} }},
  fetch: async () => ({{
    status: 200,
    ok: true,
    json: async () => ({{
      post_counts: {{ total: 1 }},
      job_counts: {{ queued: 0, running: 0, retry_wait: 0, completed: 1, failed: 0, queue_depth: 0 }},
      budget: {{ monthly_requests_used: 4, monthly_request_budget: 100, monthly_tokens_used: 200, monthly_token_budget: 10000 }},
      system: {{ health: "ok", provider_mode: "gemini", local_only_mode: false, debug_mode: false }},
      providers: {{
        configured: {{ provider_mode: "gemini", primary_gemini_model: "gemini-2.5-flash", gemini_configured: true }},
        configured_provider_limits: {{ rpm_limit: 10, tpm_limit: 50000, rpd_limit: 100 }},
        observed_usage: {{}},
        per_provider_model: [{{
          provider: "gemini",
          model_id: "gemini-2.5-flash",
          total_calls: 4,
          success_calls: 4,
          rate_limited_calls: 0,
          deferred_calls: 0,
          failed_calls: 0,
          actual_tokens: 200,
          estimated_input_tokens: 120,
          provider_reported_calls: 1,
          partially_estimated_calls: 1,
          estimated_calls: 1,
          unknown_provenance_calls: 1,
        }}],
        recent_events: [
          {{ id: 1, operation: "reconciliation", provider: "gemini", model_id: "gemini-2.5-flash", outcome: "success", actual_tokens: 20, estimated_input_tokens: 10, usage_provenance: "provider_reported", duration_ms: 10 }},
          {{ id: 2, operation: "reconciliation", provider: "gemini", model_id: "gemini-2.5-flash", outcome: "success", actual_tokens: 55, estimated_input_tokens: 30, usage_provenance: "partially_estimated", duration_ms: 12 }},
          {{ id: 3, operation: "reconciliation", provider: "gemini", model_id: "gemini-2.5-flash", outcome: "success", actual_tokens: 80, estimated_input_tokens: 40, usage_provenance: "estimated", duration_ms: 15 }},
          {{ id: 4, operation: "reconciliation", provider: "gemini", model_id: "gemini-2.5-flash", outcome: "success", actual_tokens: 45, estimated_input_tokens: 20, usage_provenance: "unknown", duration_ms: 18 }},
        ],
        active_cooldowns: [],
      }},
      recent_captured_posts: [],
      recent_completed_jobs: [],
      recent_failures: [],
    }}),
  }}),
}});

(async () => {{
  await controller.refreshAll({{ showLoading: false }});
  const evText = elements["provider-events-table"].textContent;
  assert.ok(evText.includes("Tokens (Recorded Total / Est In)"), "Event header must distinguish Recorded Total / Est In");
  assert.ok(evText.includes("20 total (Provider reported) / 10 est in"));
  assert.ok(evText.includes("55 total (Partially estimated) / 30 est in"));
  assert.ok(evText.includes("80 total (Estimated) / 40 est in"));
  assert.ok(evText.includes("45 total (Unknown) / 20 est in"));
  assert.ok(!evText.toLowerCase().includes("actual"), "Event table must not unconditionally label totals as actual");

  const modText = elements["provider-models-table"].textContent;
  assert.ok(modText.includes("Tokens (Recorded Total / Est In)"), "Aggregate header must distinguish Recorded Total / Est In");
  assert.ok(modText.includes("200 total / 120 est in"));
  assert.ok(modText.includes("Provider reported: 1"));
  assert.ok(modText.includes("Partially estimated: 1"));
  assert.ok(modText.includes("Estimated: 1"));
  assert.ok(modText.includes("Unknown: 1"));
  assert.ok(!modText.toLowerCase().includes("actual"), "Aggregate table must not unconditionally label totals as actual");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
    proc = subprocess.run(
        ["node", "-e", node_script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Node provenance test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_genuine_v8_to_v9_migration_without_usage_provenance_columns(tmp_path: Path):
    mig_file = tmp_path / "genuine_mig8.db"
    db_prep = Database(mig_file)
    db_prep.init_schema()

    # Recreate the 3 affected tables strictly WITHOUT usage_provenance columns (genuine v8 schema)
    with db_prep.connect() as conn:
        conn.execute("DELETE FROM schema_migrations WHERE version >= 9")
        conn.execute("DROP TABLE quota_reservations")
        conn.execute("DROP TABLE usage_ledger")
        conn.execute("DROP TABLE provider_call_events")

        conn.execute(
            """
            CREATE TABLE usage_ledger (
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
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE provider_call_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                post_id TEXT,
                operation TEXT NOT NULL,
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
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE quota_reservations (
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
            )
            """
        )

        # Verify columns genuinely absent before upgrade
        for tbl in ("quota_reservations", "usage_ledger", "provider_call_events"):
            cols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            assert "usage_provenance" not in cols, f"{tbl} should not have usage_provenance in v8 fixture"

        # Populate synthetic historical records across all 3 tables
        conn.execute(
            "INSERT INTO usage_ledger (month_key, day_key, provider, model, requests_count, tokens_used, action_type, created_at) "
            "VALUES ('2026-12', '2026-12-19', 'gemini', 'gemini-2.5-flash', 1, 240, 'llm_call', '2026-12-19T12:00:00+00:00')"
        )
        conn.execute(
            "INSERT INTO provider_call_events (operation, provider, model_id, outcome, duration_ms, actual_tokens, estimated_input_tokens, used_fallback, created_at) "
            "VALUES ('reconciliation', 'gemini', 'gemini-2.5-flash', 'success', 42, 240, 120, 0, '2026-12-19T12:00:00+00:00')"
        )
        conn.execute(
            """
            INSERT INTO quota_reservations (
                reservation_id, provider, model_id, quota_pool_id,
                project_scope, operation, state, requests_reserved,
                estimated_input_tokens, reserved_output_token_allowance,
                actual_input_tokens, actual_output_tokens, actual_total_tokens,
                quota_day_key, month_key, counted_against_quota,
                usage_ledger_recorded, provider_event_recorded,
                reserved_at, expires_at, dispatched_at, settled_at, updated_at
            ) VALUES (
                'hist-v8-res', 'gemini', 'gemini-2.5-flash', 'gemini:default_project_pool',
                'default', 'reconciliation', 'settled', 1,
                120, 200, 120, 120, 240,
                '2026-12-19', '2026-12', 1, 1, 1,
                '2026-12-19T12:00:00+00:00', '2026-12-19T12:02:00+00:00',
                '2026-12-19T12:00:01+00:00', '2026-12-19T12:00:02+00:00', '2026-12-19T12:00:02+00:00'
            )
            """
        )

    # Upgrade twice to prove idempotency
    upgraded = Database(mig_file)
    upgraded.init_schema()
    upgraded.init_schema()

    with upgraded.connect() as conn:
        migs = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
        assert migs == [1, 2, 3, 4, 5, 6, 7, 8, 9]
        assert conn.execute("PRAGMA integrity_check").fetchall()[0][0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []

        ul_row = conn.execute("SELECT tokens_used, usage_provenance FROM usage_ledger").fetchone()
        assert tuple(ul_row) == (240, "unknown")

        ev_row = conn.execute("SELECT actual_tokens, estimated_input_tokens, usage_provenance FROM provider_call_events").fetchone()
        assert tuple(ev_row) == (240, 120, "unknown")

        res_row = conn.execute(
            "SELECT reservation_id, actual_total_tokens, usage_provenance FROM quota_reservations"
        ).fetchone()
        assert tuple(res_row) == ("hist-v8-res", 240, "unknown")
