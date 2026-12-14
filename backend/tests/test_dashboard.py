"""Phase 2A backend, pipeline progress, and dashboard frontend tests."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.main import create_app
from app.models import PostCaptureRequest
from app.pipeline.progress import PIPELINE_STAGES
from app.pipeline.runner import run_post_analysis
from app.providers.base import ProviderError
from app.providers.mock import MockProvider
from app.providers.router import ProviderRouter


REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "app" / "dashboard"


def _capture_sample(
    client: TestClient,
    url: str,
    author: str = "creator",
    caption: str = "Sample caption",
    media_type: str = "image",
    hashtags: list[str] | None = None,
) -> str:
    resp = client.post(
        "/posts/capture",
        json={
            "url": url,
            "author": author,
            "caption": caption,
            "media_type": media_type,
            "hashtags": hashtags or [],
        },
    )
    assert resp.status_code in (200, 201), resp.text
    return resp.json()["id"]


def test_dashboard_auth_and_static_assets(app, client: TestClient) -> None:
    # HTML and static assets load locally without external CDNs
    html_resp = client.get("/dashboard")
    assert html_resp.status_code == 200
    assert "Saved Posts Organizer" in html_resp.text
    assert "http://" not in html_resp.text
    assert "https://" not in html_resp.text

    for asset_name in ("dashboard.css", "render_utils.js", "dashboard.js"):
        asset_resp = client.get(f"/dashboard/assets/{asset_name}")
        assert asset_resp.status_code == 200

    assert client.get("/dashboard/assets/../config.py").status_code in (400, 404)

    # All sensitive dashboard API endpoints reject missing/wrong Bearer tokens
    with TestClient(app) as unauth:
        for path in (
            "/dashboard/api/summary",
            "/dashboard/api/posts",
            "/dashboard/api/posts/nonexistent",
            "/dashboard/api/posts/nonexistent/thumbnail",
            "/dashboard/api/jobs",
        ):
            assert unauth.get(path).status_code == 401


def test_dashboard_summary_filters_search_pagination_and_no_bloat(
    tmp_path: Path,
) -> None:
    settings = Settings(
        db_path=str(tmp_path / "dash.db"),
        media_cache_dir=str(tmp_path / "media_cache"),
        debug_output_dir=str(tmp_path / "debug_output"),
        llm_provider="mock",
        enable_background_worker=False,
        debug_mode=False,
        api_token="dash-token",
        monthly_request_budget=100,
    )
    dash_app = create_app(settings)

    with TestClient(dash_app, headers={"Authorization": "Bearer dash-token"}) as client:
        db: Database = dash_app.state.db

        _capture_sample(
            client,
            "https://www.instagram.com/p/DASH1/",
            author="alice",
            caption="Sourdough starter guide",
            hashtags=["baking"],
        )
        p_analyzed = _capture_sample(
            client,
            "https://www.instagram.com/p/DASH2/",
            author="bob",
            caption="Python tips and async patterns",
            hashtags=["python"],
        )
        p_review = _capture_sample(
            client,
            "https://www.instagram.com/p/DASH3/",
            author="carol",
            caption="Breaking claim about fusion power",
        )
        p_failed = _capture_sample(
            client,
            "https://www.instagram.com/p/DASH4/",
            author="dave",
            caption="Broken post video",
            media_type="reel",
        )

        db.update_post_fields(
            p_analyzed,
            {
                "status": "analyzed",
                "ai_summary": "Python async best practices",
                "tags": ["python", "coding"],
                "suggested_collection": "Programming",
                "confidence": 0.92,
                "embedding": [0.1, 0.2, 0.3],
            },
        )
        with db.connect() as conn:
            for idx in range(30):
                conn.execute(
                    """
                    INSERT INTO correction_history (
                        post_id, version, previous_json, updated_json, user_note, created_at
                    ) VALUES (?, ?, '{}', '{}', ?, '2026-01-01T00:00:00Z')
                    """,
                    (p_analyzed, idx + 1, f"correction note {idx}"),
                )

        db.update_post_fields(
            p_review,
            {
                "status": "needs_review",
                "confidence": 0.41,
                "unavailable_layers": ["video_frames"],
            },
        )
        db.update_post_fields(
            p_failed,
            {
                "status": "failed",
                "last_error": "Simulated pipeline failure",
                "unavailable_layers": ["video_frames", "audio_transcription"],
            },
        )

        # Create jobs in distinct states (capture created 4 queued jobs originally)
        with db.connect() as conn:
            conn.execute("UPDATE analysis_jobs SET status = 'completed' WHERE post_id = ?", (p_analyzed,))
            conn.execute("UPDATE analysis_jobs SET status = 'running', attempts = 1 WHERE post_id = ?", (p_review,))
            conn.execute(
                "UPDATE analysis_jobs SET status = 'failed', attempts = 3, last_error = 'Simulated pipeline failure' WHERE post_id = ?",
                (p_failed,),
            )

        # Budget approaching warning (>= 80% of 100 requests)
        db.record_usage("gemini", "gemini-2.5-flash", tokens_used=1000, requests_count=85)

        summary_resp = client.get("/dashboard/api/summary")
        assert summary_resp.status_code == 200
        summary = summary_resp.json()
        assert summary["post_counts"] == {
            "total": 4,
            "pending_analysis": 1,
            "analyzing": 0,
            "analyzed": 1,
            "needs_review": 1,
            "failed": 1,
            "incomplete_media": 2,
        }
        assert summary["job_counts"]["queued"] == 1
        assert summary["job_counts"]["running"] == 1
        assert summary["job_counts"]["completed"] == 1
        assert summary["job_counts"]["failed"] == 1
        assert summary["job_counts"]["queue_depth"] == 2
        assert summary["budget"]["budget_warning"] == "approaching_limit"
        assert summary["system"]["provider_mode"] == "mock"
        assert len(summary["recent_failures"]) == 1
        assert summary["recent_failures"][0]["id"] == p_failed

        # Server-side pagination + verify correction_history/embedding are omitted from list view
        page1 = client.get("/dashboard/api/posts?status=all&page=1&page_size=2").json()
        assert page1["total"] == 4
        assert page1["total_pages"] == 2
        assert len(page1["items"]) == 2
        for item in page1["items"]:
            assert "correction_history" not in item
            assert "embedding" not in item

        # Status filters
        assert client.get("/dashboard/api/posts?status=needs_review").json()["total"] == 1
        assert client.get("/dashboard/api/posts?status=incomplete_media").json()["total"] == 2

        # Search query across collection/tags/author/caption
        search_res = client.get("/dashboard/api/posts?q=Programming").json()
        assert search_res["total"] == 1
        assert search_res["items"][0]["id"] == p_analyzed

        # Jobs endpoint
        jobs_res = client.get("/dashboard/api/jobs?status=running").json()
        assert jobs_res["total"] == 1
        assert jobs_res["items"][0]["post_id"] == p_review

        # Detail endpoint includes full correction history & normalized 10-stage progress
        detail = client.get(f"/dashboard/api/posts/{p_analyzed}").json()
        assert len(detail["correction_history"]) == 30
        assert len(detail["analysis_progress"]["stages"]) == len(PIPELINE_STAGES)


def test_dashboard_thumbnail_endpoint(app, client: TestClient, test_settings: Settings) -> None:
    from PIL import Image

    db: Database = app.state.db
    post_id = _capture_sample(client, "https://www.instagram.com/p/THUMB1/")

    cache_dir = Path(test_settings.media_cache_dir) / post_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    img_path = cache_dir / "item_0.jpg"
    Image.new("RGB", (16, 16), color=(20, 120, 200)).save(img_path, format="JPEG")
    db.update_post_fields(post_id, {"media_paths": [str(img_path)]})

    posts_res = client.get("/dashboard/api/posts").json()
    assert posts_res["items"][0]["has_thumbnail"] is True
    assert posts_res["items"][0]["thumbnail_url"] == f"/dashboard/api/posts/{post_id}/thumbnail"

    thumb_resp = client.get(f"/dashboard/api/posts/{post_id}/thumbnail")
    assert thumb_resp.status_code == 200
    assert thumb_resp.headers["content-type"].startswith("image/jpeg")

    with TestClient(app) as unauth:
        assert unauth.get(f"/dashboard/api/posts/{post_id}/thumbnail").status_code == 401


def test_legacy_sqlite_migration_preserves_rows_and_progress(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE posts (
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
        CREATE TABLE correction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            previous_json TEXT NOT NULL,
            updated_json TEXT NOT NULL,
            user_note TEXT,
            user_reason TEXT,
            user_tags_json TEXT NOT NULL DEFAULT '[]',
            final_collection TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE collections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            description TEXT,
            is_existing_instagram INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        CREATE TABLE analysis_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id TEXT NOT NULL,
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
        CREATE TABLE usage_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            month_key TEXT NOT NULL,
            day_key TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            requests_count INTEGER NOT NULL DEFAULT 0,
            tokens_used INTEGER NOT NULL DEFAULT 0,
            action_type TEXT NOT NULL,
            post_id TEXT,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        INSERT INTO posts (
            id, url, platform, shortcode, author, caption, media_type,
            ai_summary, content_type, tags_json, why_saved, fact_check_status,
            confidence, suggested_collection, user_note, status,
            created_at, updated_at, analyzed_at
        ) VALUES (
            'legacy-1', 'https://www.instagram.com/p/OLD1/', 'instagram', 'OLD1',
            'legacy_user', 'Legacy caption', 'image', 'Legacy summary', 'guide',
            '["legacy"]', 'Saved earlier', 'not_applicable', 0.9, 'Saved',
            'My private note', 'analyzed',
            '2026-01-01T00:00:00Z', '2026-01-01T00:05:00Z', '2026-01-01T00:05:00Z'
        )
        """
    )
    conn.commit()
    conn.close()

    settings = Settings(
        db_path=str(db_file),
        media_cache_dir=str(tmp_path / "media_cache"),
        debug_output_dir=str(tmp_path / "debug_output"),
        llm_provider="mock",
        enable_background_worker=False,
        api_token="legacy-token",
    )
    migrated_app = create_app(settings)
    with TestClient(migrated_app, headers={"Authorization": "Bearer legacy-token"}) as c:
        detail = c.get("/dashboard/api/posts/legacy-1").json()
        assert detail["caption"] == "Legacy caption"
        assert detail["user_note"] == "My private note"
        stages = {s["key"]: s for s in detail["analysis_progress"]["stages"]}
        assert stages["capture"]["status"] == "completed"
        assert stages["finalize"]["status"] == "completed"


def test_pipeline_progress_stages_complete_local_only_partial_and_failure(tmp_path: Path) -> None:
    from PIL import Image

    db_path = tmp_path / "prog.db"
    db = Database(str(db_path))
    db.init_schema()

    settings_local = Settings(
        db_path=str(db_path),
        media_cache_dir=str(tmp_path / "media_cache"),
        debug_output_dir=str(tmp_path / "debug"),
        llm_provider="mock",
        local_only_mode=True,
        enable_background_worker=True,
    )
    router = ProviderRouter(settings_local, db, mock=MockProvider())

    # 1. Normal local-only mock run with a checkable claim skips external fact-check cleanly
    post1, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/PROG1/",
            author="chef",
            caption="New study claims coffee reduces risk by 40 percent.",
            media_type="image",
            media_urls=[],
        )
    )
    run_post_analysis(db, settings_local, router, post1["id"])
    updated1 = db.get_post(post1["id"])
    assert updated1 is not None
    stages1 = {s["key"]: s for s in updated1["analysis_progress"]["stages"]}
    assert stages1["reconcile"]["status"] == "completed"
    assert stages1["factcheck"]["status"] == "skipped"
    assert "LOCAL_ONLY_MODE" in stages1["factcheck"]["detail"]
    assert stages1["finalize"]["status"] == "completed"

    # 2. Reel with cached thumbnail only reports partial media and unavailable audio
    post2, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/reel/PROG2/",
            author="filmmaker",
            caption="Reel with missing video stream",
            media_type="reel",
            media_urls=[],
        )
    )
    thumb_dir = Path(settings_local.media_cache_dir) / post2["id"]
    thumb_dir.mkdir(parents=True, exist_ok=True)
    thumb_file = thumb_dir / "item_0.jpg"
    Image.new("RGB", (16, 16), color=(200, 40, 40)).save(thumb_file, format="JPEG")
    run_post_analysis(db, settings_local, router, post2["id"])
    updated2 = db.get_post(post2["id"])
    assert updated2 is not None
    stages2 = {s["key"]: s for s in updated2["analysis_progress"]["stages"]}
    assert stages2["media"]["status"] == "partial"
    assert stages2["audio"]["status"] == "unavailable"
    assert "Thumbnail available; Reel video unavailable." in stages2["media"]["detail"]

    # 3. Failing reconcile preserves earlier completed stages and records sanitized failure
    class FailingProvider(MockProvider):
        def generate(self, prompt: str, **kwargs):
            if "reconcile" in prompt.lower() or kwargs.get("expect_json"):
                raise ProviderError("Simulated failure with key=?key=SECRET123")
            return super().generate(prompt, **kwargs)

    failing_router = ProviderRouter(settings_local, db, mock=FailingProvider())
    post3, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/PROG3/",
            author="reporter",
            caption="Fails during AI reconciliation",
            media_type="image",
            media_urls=[],
        )
    )
    thumb_dir3 = Path(settings_local.media_cache_dir) / post3["id"]
    thumb_dir3.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(20, 80, 180)).save(thumb_dir3 / "item_0.jpg", format="JPEG")
    try:
        run_post_analysis(db, settings_local, failing_router, post3["id"])
        assert False, "Expected ProviderError"
    except ProviderError:
        pass
    updated3 = db.get_post(post3["id"])
    assert updated3 is not None
    stages3 = {s["key"]: s for s in updated3["analysis_progress"]["stages"]}
    assert stages3["capture"]["status"] == "completed"
    assert stages3["media"]["status"] == "completed"
    assert stages3["ocr"]["status"] == "completed"
    assert stages3["vision"]["status"] == "completed"
    assert stages3["similar_posts"]["status"] == "completed"
    assert stages3["reconcile"]["status"] == "failed"
    assert "SECRET123" not in stages3["reconcile"]["detail"]


def test_dashboard_frontend_js_behavior_and_xss_safety() -> None:
    node_script = rf"""
const assert = require("node:assert/strict");
const utils = require({json.dumps(str(DASHBOARD_DIR / "render_utils.js"))});
const {{ createDashboardController }} = require({json.dumps(str(DASHBOARD_DIR / "dashboard.js"))});

// 1. Safe URL validation & link rendering
assert.equal(utils.safeHttpUrl("https://instagram.com/p/abc/"), "https://instagram.com/p/abc/");
assert.equal(utils.safeHttpUrl("javascript:alert(1)"), null);
assert.equal(utils.safeHttpUrl("data:text/html,<script>alert(1)</script>"), null);
assert.equal(utils.safeHttpUrl("not a url"), null);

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
    querySelectorAll(sel) {{
      const out = [];
      const walk = (node) => {{
        for (const c of node.children || []) {{
          if (sel === ".nav-tab" && c.className.includes("nav-tab")) out.push(c);
          if (sel === ".chip" && c.className.includes("chip")) out.push(c);
          if (sel === "[data-metric]" && c.attributes["data-metric"]) out.push(c);
          walk(c);
        }}
      }};
      walk(this);
      return out;
    }},
  }};
  Object.defineProperty(el, "textContent", {{
    get() {{
      if (this.children.length === 0) return this._text;
      return this._text + this.children.map(c => c.textContent).join("");
    }},
    set(v) {{
      this._text = String(v ?? "");
      this.children = [];
    }},
  }});
  Object.defineProperty(el, "innerHTML", {{
    set() {{ throw new Error("Forbidden innerHTML usage!"); }},
    get() {{ return ""; }},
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
  "provider-events-table", "posts-status-filters", "posts-platform-filter",
  "posts-search-input", "posts-page-size", "posts-loading", "posts-container",
  "posts-page-info", "posts-prev-btn", "posts-next-btn", "queue-status-filters",
  "queue-counts-strip", "queue-loading", "queue-container", "queue-page-info",
  "queue-prev-btn", "queue-next-btn", "inspector-empty", "inspector-content",
  "inspector-back-btn", "inspector-browse-btn", "inspector-badges",
  "inspector-title", "inspector-subtitle", "inspector-source-link-slot",
  "inspector-reanalyze-btn", "inspector-warning-slot", "inspector-pipeline-map",
  "inspector-capture-panel", "inspector-ai-panel", "inspector-factcheck-panel",
  "inspector-notes-panel", "inspector-provider-events"
];
const elements = Object.fromEntries(ids.map(id => [id, makeElement("div")]));
const rootBody = makeElement("body");
Object.values(elements).forEach(el => rootBody.appendChild(el));

const fakeDoc = {{
  hidden: false,
  body: rootBody,
  createElement: makeElement,
  getElementById: (id) => elements[id] || null,
  querySelectorAll: (sel) => rootBody.querySelectorAll(sel),
  addEventListener: () => {{}},
}};

const memStore = new Map();
const fakeSession = {{
  getItem: (k) => memStore.get(k) ?? null,
  setItem: (k, v) => memStore.set(k, String(v)),
  removeItem: (k) => memStore.delete(k),
}};

const store = utils.createTokenStore(fakeSession);
store.set("secret-tok");
assert.equal(store.get(), "secret-tok");
store.clear();
assert.equal(store.hasToken(), false);

assert.equal(
  utils.buildPostsQueryParams({{ status: "needs_review", q: "baking", page: 2, pageSize: 15 }}),
  "status=needs_review&q=baking&page=2&page_size=15"
);

const pipelineContainer = makeElement("div");
utils.renderPipelineMap(fakeDoc, pipelineContainer, {{
  current_stage: "vision",
  updated_at: "2026-01-01T00:00:00Z",
  stages: [
    {{ key: "capture", label: "Capture", status: "completed", detail: "Saved" }},
    {{ key: "media", label: "Media", status: "partial", detail: "Thumbnail only" }},
    {{ key: "ocr", label: "OCR", status: "skipped", detail: "No frames" }},
    {{ key: "audio", label: "Audio", status: "unavailable", detail: "No video" }},
    {{ key: "vision", label: "Vision", status: "running", detail: "Working" }},
    {{ key: "reconcile", label: "Reconcile", status: "pending", detail: "Waiting" }},
    {{ key: "factcheck", label: "Fact-check", status: "failed", detail: "<img src=x onerror=alert(1)>" }},
  ],
}});
assert.ok(pipelineContainer.textContent.includes("<img src=x onerror=alert(1)>"));

let fetchBehavior = "ok";
const fakeWin = {{
  setInterval: () => 1,
  clearInterval: () => {{}},
  setTimeout: () => 2,
  clearTimeout: () => {{}},
  confirm: () => true,
}};
let cookieAuthed = false;
let lastLogoutCsrf = null;
const controller = createDashboardController({{
  window: fakeWin,
  document: fakeDoc,
  sessionStorage: fakeSession,
  URL: {{ createObjectURL: () => "blob:fake", revokeObjectURL: () => {{}} }},
  fetch: async (url, opts) => {{
    assert.ok(!url.includes("secret"), "Token must never appear in URL");
    if (fetchBehavior === "offline") throw new Error("Connection refused");
    if (fetchBehavior === "401") return {{ status: 401, ok: false }};
    if (url === "/dashboard/api/auth/session") {{
      return {{
        status: 200,
        ok: true,
        json: async () => (
          cookieAuthed
            ? {{ authenticated: true, auth_method: "session_cookie", csrf_token: "csrf-node-1" }}
            : {{ authenticated: false, auth_method: null, csrf_token: null }}
        ),
      }};
    }}
    if (url === "/dashboard/auth/logout") {{
      lastLogoutCsrf = opts && opts.headers && opts.headers["X-CSRF-Token"];
      cookieAuthed = false;
      return {{ status: 200, ok: true, json: async () => ({{ ok: true }}) }};
    }}
    if (url.startsWith("/dashboard/api/summary")) {{
      return {{
        status: 200,
        ok: true,
        json: async () => ({{
          post_counts: {{ total: 1, pending_analysis: 0, analyzing: 0, analyzed: 1, needs_review: 0, failed: 0, incomplete_media: 0 }},
          job_counts: {{ queued: 0, running: 0, retry_wait: 0, completed: 1, failed: 0, queue_depth: 0 }},
          budget: {{ monthly_requests_used: 90, monthly_request_budget: 100, monthly_requests_remaining: 10, monthly_tokens_used: 0, monthly_token_budget: 1000, monthly_tokens_remaining: 1000, llm_budget_remaining: true, request_pct: 90, token_pct: 0, budget_warning: "approaching_limit", daily_moves_used: 0, daily_move_cap: 25 }},
          system: {{ health: "ok", provider_mode: "mock", local_only_mode: true, debug_mode: false, gemini_configured: false, ollama_enabled: false }},
          providers: {{ configured: {{ provider_mode: "mock", primary_gemini_model: "gemini-3.8-flash", gemini_configured: false, ollama_enabled: false }}, configured_provider_limits: {{ rpm_limit: null, tpm_limit: null, rpd_limit: null }}, observed_usage: {{}}, per_provider_model: [], recent_events: [], active_cooldowns: [] }},
          recent_captured_posts: [],
          recent_completed_jobs: [],
          recent_failures: [{{ id: "p1", author: "<script>alert(1)</script>", status: "failed", last_error: "<svg onload=alert(2)>", updated_at: "2026-01-01T00:00:00Z" }}],
        }}),
      }};
    }}
    return {{ status: 200, ok: true, json: async () => ({{ items: [], total: 0, page: 1, page_size: 25, total_pages: 1, counts: {{}} }}) }};
  }},
}});

(async () => {{
  await controller.init();
  assert.equal(elements["auth-panel"].hidden, false);
  assert.equal(elements["dashboard-workspace"].hidden, true);

  store.set("valid-token");
  await controller.refreshAll({{ showLoading: true }});
  assert.equal(elements["dashboard-workspace"].hidden, false);
  assert.equal(elements["auth-panel"].hidden, true);
  assert.equal(elements["budget-alert"].hidden, false);
  assert.ok(elements["system-runtime-grid"].textContent.includes("Disabled"));
  assert.ok(elements["provider-config-grid"].textContent.includes("Disabled"));
  assert.ok(elements["recent-failures-list"].textContent.includes("<script>alert(1)</script>"));

  fetchBehavior = "offline";
  await controller.refreshAll({{ showLoading: false }});
  assert.equal(elements["offline-banner"].hidden, false);
  assert.equal(elements["connection-badge"].textContent, "Disconnected");

  controller.renderInspector({{
    id: "p-xss",
    url: "javascript:alert(99)",
    author: "<script>bad()</script>",
    caption: "<b>caption</b>",
    hashtags: ["tag1"],
    top_comments: ["<img src=x onerror=alert(3)>"],
    media_type: "image",
    media_paths: [],
    tags: [],
    fact_check_status: "disputed",
    fact_check_results: [{{ claim: "Earth is flat", verdict: "disputed", sources: [{{ url: "javascript:evil()", title: "Bad link" }}] }}],
    user_note: "<script>note</script>",
    correction_history: [],
    status: "analyzed",
    analysis_progress: {{ current_stage: null, updated_at: "2026-01-01T00:00:00Z", stages: [] }},
  }});
  assert.equal(elements["inspector-source-link-slot"].children[0].tagName, "SPAN");
  assert.ok(elements["inspector-notes-panel"].textContent.includes("<script>note</script>"));

  await elements["logout-btn"].listeners.click[0]();
  assert.equal(store.hasToken(), false);
  assert.equal(elements["auth-panel"].hidden, false);

  // Cookie session auto-login & CSRF logout without touching sessionStorage
  fetchBehavior = "ok";
  cookieAuthed = true;
  const cookieOk = await controller.checkSessionStatus();
  assert.equal(cookieOk, true);
  assert.equal(controller.state.authMethod, "session_cookie");
  assert.equal(store.hasToken(), false);
  await controller.refreshAll({{ showLoading: true }});
  assert.equal(elements["dashboard-workspace"].hidden, false);
  await elements["logout-btn"].listeners.click[0]();
  assert.equal(lastLogoutCsrf, "csrf-node-1");
  assert.equal(elements["auth-panel"].hidden, false);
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
    assert proc.returncode == 0, f"Node frontend test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_provider_observability_events_limits_fallback_and_cooldowns(tmp_path: Path) -> None:
    import httpx
    from app.providers.gemini import GeminiProvider
    from app.providers.ollama import OllamaProvider
    from app.queue import process_one_job

    secret_key = "AIzaSyFakeTelemetrySecretKey123456"
    private_caption = "CONFIDENTIAL_CAPTION_SHOULD_NOT_APPEAR_IN_PROVIDER_EVENTS"
    private_note = "PRIVATE_NOTE_MUST_NOT_LEAK"

    # 1. Verify unset limits never invent fake defaults; set RPM explicitly on second check
    settings = Settings(
        db_path=str(tmp_path / "obs.db"),
        media_cache_dir=str(tmp_path / "media_cache"),
        debug_output_dir=str(tmp_path / "debug"),
        llm_provider="auto",
        ollama_fallback_enabled=True,
        gemini_api_key=secret_key,
        gemini_model="gemini-3.8-flash",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="qwen2.5vl:7b",
        ollama_text_model="qwen2.5:7b",
        enable_background_worker=False,
        api_token="obs-tok",
        gemini_rpm_limit=15,
    )
    app = create_app(settings)
    db: Database = app.state.db

    gemini_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                429,
                headers={"Retry-After": "45"},
                text=f"Rate limit exceeded for key={secret_key}",
            )
        )
    )
    ollama_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps(
                            {
                                "about": "Cooking video",
                                "content_type": "recipe",
                                "summary": "Quick pasta recipe",
                                "tags": ["cooking"],
                                "claims": [],
                                "why_saved": "Try cooking later",
                                "suggested_collection": "Recipes",
                                "propose_new_collection": True,
                                "confidence": 0.9,
                                "signals_mismatch": False,
                                "signals_mismatch_reason": None,
                            }
                        )
                    },
                    "prompt_eval_count": 120,
                    "eval_count": 45,
                },
            )
        )
    )

    router = ProviderRouter(
        settings,
        db,
        gemini=GeminiProvider(api_key=secret_key, model="gemini-3.8-flash", client=gemini_client),
        ollama=OllamaProvider(
            base_url="http://127.0.0.1:11434",
            vision_model="qwen2.5vl:7b",
            text_model="qwen2.5:7b",
            client=ollama_client,
        ),
    )

    with TestClient(app, headers={"Authorization": "Bearer obs-tok"}) as client:
        active_settings = settings.model_copy(update={"enable_background_worker": True})
        active_router = ProviderRouter(
            active_settings,
            db,
            gemini=GeminiProvider(api_key=secret_key, model="gemini-3.8-flash", client=gemini_client),
            ollama=OllamaProvider(
                base_url="http://127.0.0.1:11434",
                vision_model="qwen2.5vl:7b",
                text_model="qwen2.5:7b",
                client=ollama_client,
            ),
        )
        post_id = _capture_sample(
            client,
            "https://www.instagram.com/p/OBS1/",
            author="chef_obs",
            caption=private_caption,
        )
        db.update_post_fields(post_id, {"user_note": private_note})

        assert process_one_job(db, active_settings, active_router) is True

        # Simulate a second post queued and rate-limited by both Gemini and Ollama to test cooldown view
        post2_id = _capture_sample(
            client,
            "https://www.instagram.com/p/OBS2/",
            author="cooldown_user",
            caption="Queued cooldown test",
        )
        offline_ollama = httpx.Client(
            transport=httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectError("down")))
        )
        cooldown_router = ProviderRouter(
            active_settings,
            db,
            gemini=GeminiProvider(api_key=secret_key, model="gemini-3.8-flash", client=gemini_client),
            ollama=OllamaProvider(base_url="http://127.0.0.1:11434", client=offline_ollama),
        )
        assert process_one_job(db, active_settings, cooldown_router) is True

        summary = client.get("/dashboard/api/summary").json()
        prov = summary["providers"]
        assert prov["configured"]["provider_mode"] == "auto"
        assert prov["configured"]["primary_gemini_model"] == "gemini-3.8-flash"
        assert prov["configured_provider_limits"]["source"] == "user_configured"
        assert prov["configured_provider_limits"]["rpm_limit"] == 15
        assert prov["configured_provider_limits"]["tpm_limit"] is None
        assert prov["configured_provider_limits"]["rpd_limit"] is None

        # Per-model and recent events contain sanitized records without leaking secrets/private text
        models_map = {(m["provider"], m["model_id"]): m for m in prov["per_provider_model"]}
        assert models_map[("gemini", "gemini-3.8-flash")]["rate_limited_calls"] == 2
        assert models_map[("ollama", "qwen2.5:7b")]["success_calls"] == 1
        assert models_map[("ollama", "qwen2.5:7b")]["fallback_calls"] == 2
        assert models_map[("ollama", "qwen2.5:7b")]["actual_tokens"] == 165

        raw_prov_json = json.dumps(prov)
        assert secret_key not in raw_prov_json
        assert private_caption not in raw_prov_json
        assert private_note not in raw_prov_json

        # Cooldown job is surfaced cleanly in summary.active_cooldowns and /jobs
        assert len(prov["active_cooldowns"]) == 1
        assert prov["active_cooldowns"][0]["post_id"] == post2_id
        jobs = client.get("/dashboard/api/jobs?status=retry_wait").json()["items"]
        assert len(jobs) == 1
        assert jobs[0]["is_cooldown"] is True

        # Post list & detail show actual LLM used + platform-neutral filter works
        posts_res = client.get("/dashboard/api/posts?platform=instagram").json()
        assert posts_res["total"] == 2
        item1 = next(x for x in posts_res["items"] if x["id"] == post_id)
        assert item1["llm_usage"]["mode_label"] == "Local Ollama"
        assert "qwen2.5:7b" in item1["llm_usage"]["models"]

        detail = client.get(f"/dashboard/api/posts/{post_id}").json()
        assert len(detail["provider_events"]) == 2
        assert {e["outcome"] for e in detail["provider_events"]} == {"rate_limited", "success"}
        assert detail["provider_events"][0]["operation"] == "reconciliation"

        # Exceeding app budget records a 'deferred' event
        db.record_usage("gemini", "gemini-3.8-flash", tokens_used=settings.monthly_token_budget, requests_count=1)
        try:
            active_router.generate("test deferred prompt", post_id=post2_id, operation="reconciliation")
            assert False, "Expected BudgetExceededError"
        except Exception:
            pass
        deferred_evs = db.get_post_provider_events(post2_id)
        assert any(ev["outcome"] == "deferred" and ev["error_category"] == "budget_exceeded" for ev in deferred_evs)


def test_dashboard_shows_ollama_disabled_when_not_configured(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        db_path=str(tmp_path / "no_ollama.db"),
        media_cache_dir=str(tmp_path / "mc"),
        debug_output_dir=str(tmp_path / "do"),
        enable_background_worker=False,
        api_token="no-ollama-tok",
    )
    app = create_app(settings)
    with TestClient(app, headers={"Authorization": "Bearer no-ollama-tok"}) as client:
        summary = client.get("/dashboard/api/summary").json()
        assert summary["system"]["provider_mode"] == "gemini"
        assert summary["system"]["ollama_enabled"] is False
        assert summary["system"]["ollama_model"] is None
        assert summary["providers"]["configured"]["ollama_enabled"] is False
        assert summary["providers"]["configured"]["ollama_vision_model"] is None


def test_dashboard_bootstrap_cookie_csrf_replay_and_origin(tmp_path: Path) -> None:
    from PIL import Image

    ext_origin = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
    other_ext_origin = "chrome-extension://pppppppppppppppppppppppppppppppp"
    settings = Settings(
        _env_file=None,
        db_path=str(tmp_path / "auth.db"),
        media_cache_dir=str(tmp_path / "mc"),
        debug_output_dir=str(tmp_path / "do"),
        llm_provider="mock",
        enable_background_worker=False,
        api_token="permanent-secret-token",
    )
    app = create_app(settings)
    db: Database = app.state.db

    # Create a post + cached thumbnail to test cookie-protected endpoints
    with TestClient(app, headers={"Authorization": "Bearer permanent-secret-token"}) as admin:
        post_id = _capture_sample(admin, "https://www.instagram.com/p/COOKIE1/", author="cookie_tester")
    cache_dir = Path(settings.media_cache_dir) / post_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), color=(40, 140, 220)).save(cache_dir / "item_0.jpg", format="JPEG")

    with TestClient(app) as anon:
        # 1. Unauthenticated checks
        assert anon.get("/dashboard/api/auth/session").json()["authenticated"] is False
        assert anon.post("/dashboard/auth/bootstrap").status_code == 401
        assert anon.get("/dashboard/api/summary").status_code == 401

        # Wrong host rejected even with Bearer
        assert (
            anon.post(
                "/dashboard/auth/bootstrap",
                headers={
                    "Authorization": "Bearer permanent-secret-token",
                    "Host": "evil.example:8765",
                    "Origin": ext_origin,
                },
            ).status_code
            == 403
        )
        # Disallowed origin rejected
        assert (
            anon.post(
                "/dashboard/auth/bootstrap",
                headers={
                    "Authorization": "Bearer permanent-secret-token",
                    "Origin": "https://evil.example",
                },
            ).status_code
            == 403
        )

        # 2. Valid extension bootstrap request issues single-use short-lived token (never permanent token)
        boot_resp = anon.post(
            "/dashboard/auth/bootstrap",
            headers={
                "Authorization": "Bearer permanent-secret-token",
                "Origin": ext_origin,
            },
        )
        assert boot_resp.status_code == 200
        boot = boot_resp.json()
        bootstrap_token = boot["bootstrap_token"]
        assert bootstrap_token
        assert bootstrap_token != "permanent-secret-token"
        assert boot["expires_in_seconds"] == 60

        # Arbitrary site origin cannot exchange even with token
        assert (
            anon.post(
                "/dashboard/auth/exchange",
                data={"bootstrap_token": bootstrap_token},
                headers={"Origin": "https://evil.example"},
                follow_redirects=False,
            ).status_code
            == 403
        )
        # Another extension origin cannot steal the bound bootstrap token (returns 403 and invalidates it)
        assert (
            anon.post(
                "/dashboard/auth/exchange",
                data={"bootstrap_token": bootstrap_token},
                headers={"Origin": other_ext_origin},
                follow_redirects=False,
            ).status_code
            == 403
        )
        # Non-navigation Origin: null (e.g. sandboxed fetch) must remain 403 Forbidden
        assert (
            anon.post(
                "/dashboard/auth/exchange",
                json={"bootstrap_token": bootstrap_token},
                headers={"Origin": "null", "Sec-Fetch-Mode": "cors", "Sec-Fetch-Dest": "empty"},
                follow_redirects=False,
            ).status_code
            == 403
        )
        # Browser cross-scheme extension form POST sends Origin: null with Sec-Fetch-Mode=navigate & Sec-Fetch-Dest=document
        nav_boot = anon.post(
            "/dashboard/auth/bootstrap",
            headers={"Authorization": "Bearer permanent-secret-token", "Origin": ext_origin},
        ).json()["bootstrap_token"]
        nav_exch = anon.post(
            "/dashboard/auth/exchange",
            data={"bootstrap_token": nav_boot},
            headers={
                "Origin": "null",
                "Sec-Fetch-Site": "cross-site",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-Dest": "document",
            },
            follow_redirects=False,
        )
        assert nav_exch.status_code == 303
        assert nav_exch.headers["location"] == "/dashboard"
        assert "sp_dash_session=" in nav_exch.headers.get("set-cookie", "")
        anon.cookies.clear()

        # Replaying nav_boot fails cleanly with HTML fallback error on document request
        nav_replay = anon.post(
            "/dashboard/auth/exchange",
            data={"bootstrap_token": nav_boot},
            headers={
                "Origin": "null",
                "Sec-Fetch-Site": "cross-site",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-Dest": "document",
            },
            follow_redirects=False,
        )
        assert nav_replay.status_code == 401
        assert "Dashboard Manual Sign-In" in nav_replay.text

        # Issue fresh bootstrap token for legitimate exchange & verify cookie/redirect
        bootstrap_token = anon.post(
            "/dashboard/auth/bootstrap",
            headers={"Authorization": "Bearer permanent-secret-token", "Origin": ext_origin},
        ).json()["bootstrap_token"]

        # 3. Valid form exchange sets HttpOnly SameSite=Lax Path=/dashboard cookie and 303 redirects
        exch = anon.post(
            "/dashboard/auth/exchange",
            data={"bootstrap_token": bootstrap_token},
            headers={"Origin": ext_origin},
            follow_redirects=False,
        )
        assert exch.status_code == 303
        assert exch.headers["location"] == "/dashboard"
        set_cookie = exch.headers.get("set-cookie", "")
        assert "sp_dash_session=" in set_cookie
        assert "HttpOnly" in set_cookie
        assert "SameSite=lax" in set_cookie.lower() or "samesite=lax" in set_cookie.lower()
        assert "Path=/dashboard" in set_cookie

        # 4. Replay of single-use bootstrap token is rejected with 401
        replay = anon.post(
            "/dashboard/auth/exchange",
            data={"bootstrap_token": bootstrap_token},
            headers={"Origin": ext_origin},
            follow_redirects=False,
        )
        assert replay.status_code == 401

        # 5. Expired bootstrap token is rejected with 401
        boot2 = anon.post(
            "/dashboard/auth/bootstrap",
            headers={"Authorization": "Bearer permanent-secret-token", "Origin": ext_origin},
        ).json()["bootstrap_token"]
        with db.connect() as conn:
            conn.execute("UPDATE dashboard_bootstrap_tokens SET expires_at = '2020-01-01T00:00:00+00:00'")
        assert (
            anon.post(
                "/dashboard/auth/exchange",
                data={"bootstrap_token": boot2},
                headers={"Origin": ext_origin},
                follow_redirects=False,
            ).status_code
            == 401
        )

        # 6. Cookie session authenticates dashboard reads & returns CSRF token without exposing permanent token
        sess_info = anon.get("/dashboard/api/auth/session").json()
        assert sess_info["authenticated"] is True
        assert sess_info["auth_method"] == "session_cookie"
        csrf_token = sess_info["csrf_token"]
        assert csrf_token
        assert "permanent-secret-token" not in json.dumps(sess_info)

        assert anon.get("/dashboard/api/summary").status_code == 200
        assert anon.get(f"/dashboard/api/posts/{post_id}/thumbnail").status_code == 200

        # Cookie never authorizes extension/Bearer routes
        assert anon.get("/stats").status_code == 401

        # 7. Mutating dashboard endpoint enforces Origin + X-CSRF-Token when cookie-authenticated
        assert anon.post(f"/dashboard/api/posts/{post_id}/reanalyze").status_code == 403
        assert (
            anon.post(
                f"/dashboard/api/posts/{post_id}/reanalyze",
                headers={"Origin": "https://evil.example", "X-CSRF-Token": csrf_token},
            ).status_code
            == 403
        )
        ok_reanalyze = anon.post(
            f"/dashboard/api/posts/{post_id}/reanalyze",
            headers={"Origin": "http://127.0.0.1:8765", "X-CSRF-Token": csrf_token},
        )
        assert ok_reanalyze.status_code == 200
        assert ok_reanalyze.json()["status"] == "pending_analysis"

        # 8. Logout requires CSRF and revokes the session
        assert anon.post("/dashboard/auth/logout").status_code == 403
        out = anon.post(
            "/dashboard/auth/logout",
            headers={"Origin": "http://127.0.0.1:8765", "X-CSRF-Token": csrf_token},
        )
        assert out.status_code == 200
        assert anon.get("/dashboard/api/auth/session").json()["authenticated"] is False
        assert anon.get("/dashboard/api/summary").status_code == 401

        # 9. Manual Bearer token recovery still works cleanly
        assert (
            anon.get(
                "/dashboard/api/summary",
                headers={"Authorization": "Bearer permanent-secret-token"},
            ).status_code
            == 200
        )


def test_dashboard_distinguishes_historical_usage_thumbnail_vs_frames_and_retries(tmp_path: Path) -> None:
    from PIL import Image

    settings = Settings(
        _env_file=None,
        db_path=str(tmp_path / "accuracy.db"),
        media_cache_dir=str(tmp_path / "mc"),
        debug_output_dir=str(tmp_path / "do"),
        llm_provider="mock",
        enable_background_worker=False,
        api_token="acc-tok",
    )
    app = create_app(settings)
    db: Database = app.state.db

    with TestClient(app, headers={"Authorization": "Bearer acc-tok"}) as client:
        # 1. Historical analyzed post without provider_call_events
        p_hist = _capture_sample(client, "https://www.instagram.com/p/HIST1/", author="hist_author")
        db.update_post_fields(
            p_hist,
            {
                "status": "analyzed",
                "ai_summary": "Pre-telemetry summary",
                "analyzed_at": "2026-01-01T00:00:00Z",
            },
        )
        with db.connect() as conn:
            conn.execute("UPDATE posts SET analysis_progress_json = '{}' WHERE id = ?", (p_hist,))

        # 2. Thumbnail-only Reel vs Video with extracted frames
        p_thumb_reel = _capture_sample(
            client, "https://www.instagram.com/reel/REELTHUMB/", author="reel_thumb", media_type="reel"
        )
        db.update_post_fields(
            p_thumb_reel,
            {"unavailable_layers": ["thumbnail_only", "video_frames", "audio_classification", "audio_transcription"]},
        )
        tdir = Path(settings.media_cache_dir) / p_thumb_reel
        tdir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (10, 10)).save(tdir / "item_0.jpg", format="JPEG")

        p_frames_reel = _capture_sample(
            client, "https://www.instagram.com/reel/REELFRAMES/", author="reel_frames", media_type="reel"
        )
        fdir = Path(settings.media_cache_dir) / p_frames_reel / "frames"
        fdir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (10, 10)).save(fdir / "frame_00.jpg", format="JPEG")
        Image.new("RGB", (10, 10)).save(fdir / "frame_01.jpg", format="JPEG")

        # 3. Ordinary retry_wait job vs rate-limit cooldown job
        with db.connect() as conn:
            conn.execute(
                "UPDATE analysis_jobs SET status = 'retry_wait', last_error = 'RuntimeError: temp glitch' WHERE post_id = ?",
                (p_thumb_reel,),
            )
            conn.execute(
                "UPDATE analysis_jobs SET status = 'retry_wait', last_error = 'RateLimitError: 429 limit' WHERE post_id = ?",
                (p_frames_reel,),
            )

        posts_map = {item["id"]: item for item in client.get("/dashboard/api/posts").json()["items"]}
        assert posts_map[p_hist]["llm_usage"]["mode_label"] == "Historical usage unavailable"
        assert posts_map[p_thumb_reel]["llm_usage"]["mode_label"] == "Pending / Not called"
        assert posts_map[p_thumb_reel]["media_evidence"]["kind"] == "thumbnail_only"
        assert posts_map[p_frames_reel]["media_evidence"]["kind"] == "video_frames"
        assert posts_map[p_frames_reel]["media_evidence"]["frames_extracted_count"] == 2

        detail_hist = client.get(f"/dashboard/api/posts/{p_hist}").json()
        assert detail_hist["analysis_progress"]["legacy_inferred"] is True
        assert detail_hist["analysis_progress"]["reusable_checkpoints_enabled"] is False

        summary = client.get("/dashboard/api/summary").json()
        cooldowns = summary["providers"]["active_cooldowns"]
        assert len(cooldowns) == 1
        assert cooldowns[0]["post_id"] == p_frames_reel

        jobs = {j["post_id"]: j for j in client.get("/dashboard/api/jobs?status=retry_wait").json()["items"]}
        assert jobs[p_thumb_reel]["is_cooldown"] is False
        assert jobs[p_frames_reel]["is_cooldown"] is True


def test_extension_dashboard_handoff_js() -> None:
    handoff_js = REPO_ROOT / "extension" / "popup" / "dashboard_handoff.js"
    node_script = rf"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const code = fs.readFileSync({json.dumps(str(handoff_js))}, "utf8");

let domReadyCb = null;
let submitted = false;
const els = {{
  statusMsg: {{ textContent: "" }},
  errorMsg: {{ hidden: true, textContent: "" }},
  manualWrap: {{ hidden: true }},
  manualLink: {{ href: "http://127.0.0.1:8765/dashboard" }},
  handoffForm: {{ action: "", submit: () => {{ submitted = true; }} }},
  bootstrapTokenInput: {{ value: "" }},
}};

const context = {{
  document: {{
    addEventListener: (ev, fn) => {{ if (ev === "DOMContentLoaded") domReadyCb = fn; }},
    getElementById: (id) => els[id],
  }},
  chrome: {{
    runtime: {{
      sendMessage: async (msg) => {{
        assert.equal(msg.type, "CONSUME_DASHBOARD_HANDOFF");
        return {{
          ok: true,
          data: {{
            bootstrapToken: "single-use-boot-123",
            exchangeUrl: "http://127.0.0.1:8765/dashboard/auth/exchange",
          }},
        }};
      }},
    }},
  }},
  URL,
}};

const vm = require("node:vm");
vm.runInNewContext(code, context);
(async () => {{
  await domReadyCb();
  assert.equal(submitted, true);
  assert.equal(els.handoffForm.action, "http://127.0.0.1:8765/dashboard/auth/exchange");
  assert.equal(els.bootstrapTokenInput.value, "single-use-boot-123");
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
    assert proc.returncode == 0, f"Handoff JS test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_worker_disabled_allows_dashboard_and_capture_without_dispatch(tmp_path: Path) -> None:
    """Containment test: ENABLE_BACKGROUND_WORKER=false serves dashboard & captures without dispatching LLM jobs."""
    settings = Settings(
        _env_file=None,
        db_path=str(tmp_path / "paused.db"),
        media_cache_dir=str(tmp_path / "mc"),
        debug_output_dir=str(tmp_path / "do"),
        llm_provider="gemini",
        gemini_api_key="AIzaSyDummyKeyForPausedContainment",
        enable_background_worker=False,
        api_token="paused-tok",
    )
    app = create_app(settings)
    with TestClient(app, headers={"Authorization": "Bearer paused-tok"}) as client:
        assert app.state.worker._thread is None
        post_id = _capture_sample(client, "https://www.instagram.com/p/PAUSED1/", caption="Captured while paused")
        summary = client.get("/dashboard/api/summary").json()
        assert summary["post_counts"]["pending_analysis"] == 1
        assert summary["job_counts"]["queued"] == 1
        assert summary["job_counts"]["running"] == 0
        detail = client.get(f"/dashboard/api/posts/{post_id}").json()
        assert detail["status"] == "pending_analysis"
        assert detail["llm_usage"]["mode_label"] == "Pending / Not called"

