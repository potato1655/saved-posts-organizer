# Testing & Milestone Verification Guide

## Automated Backend Suite

Run all automated backend tests (milestones 1–8, Phase 1 security hardening, and Phase 2A dashboard):

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -v
```

---

## Milestone-by-Milestone Verification

### Milestone 1: Repo, Backend Skeleton, SQLite Schema, Health
- Start server: `uvicorn app.main:app --host 127.0.0.1 --port 8765`
- Check `GET http://127.0.0.1:8765/health` -> returns `{"status": "ok", "db_ok": true, ...}`.
- Automated: `backend/tests/test_health_and_db.py`.

### Milestone 2: Extension Overlay & Capture
- Syntax-check extension files: `node --check extension/config/selectors.js` (and `background/`, `content/`, `popup/`).
- Load `extension/` via `chrome://extensions/` -> **Load unpacked**.
- Open `https://www.instagram.com/<your-user>/saved/` or click **Save** on a post.
- Verify the **Saved Posts Organizer** overlay renders on the post and `GET /posts` lists the newly captured post immediately with `status: "pending_analysis"`.
- Automated: `backend/tests/test_posts_api.py`.

### Milestone 3: Real Text & Image Analysis (Gemini Default + Optional Ollama)
- Set `GEMINI_API_KEY` in `.env` (`LLM_PROVIDER=gemini` is default; Ollama is disabled unless `LLM_PROVIDER=ollama` or `LLM_PROVIDER=auto` + `OLLAMA_FALLBACK_ENABLED=true`).
- Verify `GeminiProvider` handles multimodal inline images, default mode does not probe Ollama on `429`, and explicit opt-in Ollama fallback works when enabled.
- Automated: `backend/tests/test_providers.py`.

### Milestone 4: Video & Reels Pipeline (Frames, OCR, Whisper, Audio Classification, Reconciliation)
- Tested with synthetic MP4 video + AAC audio (`PyAV`), text-rendered PNGs (`RapidOCR`), steady music vs. modulated speech WAVs, and mismatch/low-confidence reconciliation.
- Verify `DEBUG_OUTPUT_DIR/{post_id}/` contains `frames.json`, `ocr.txt`, `transcript.txt`, and `reconcile_raw.json`.
- Automated: `backend/tests/test_pipeline_media_ocr_audio.py`.

### Milestone 5: Correction Loop with Embeddings & Similar-Post Examples
- Edit a post's note/reason/collection via `PATCH /posts/{id}` or the overlay's **Save Edits** / **Re-analyze** buttons.
- Verify `correction_history` increments `version` and `find_similar_posts` retrieves top similar posts into the reconciliation prompt.
- Automated: `backend/tests/test_embeddings_corrections.py`.

### Milestone 6: Collection Suggestion & Confirm-to-Move Flow
- Verify existing collections are preferred over proposing new ones.
- Click **Confirm Move** in the overlay (or `POST /posts/{id}/confirm-move` with `confirmed_by_user: true`).
- Verify `confirmed_by_user: false` returns `400` and exceeding `DAILY_MOVE_CAP` returns `429`.
- Automated: `backend/tests/test_collections_and_move.py`.

### Milestone 7: Fact-Check Pass
- Capture or load a post with a checkable factual claim (e.g., `FIXTURE_MISMATCH_2` in `backend/fixtures/sample_posts.json`).
- Verify opinions return `not_applicable`, checkable claims return `supported`/`disputed`/`unverifiable` with source URLs, and personal `user_note` never overrides the verdict.
- Automated: `backend/tests/test_factcheck.py`.

### Milestone 8: Budget Cap, Retry Queue, Logging, Replay & Fixtures
- Load and analyze fixture posts without Instagram:
  ```powershell
  cd backend
  ..\.venv\Scripts\python.exe scripts\replay_post.py --load-fixtures --analyze-all --provider mock
  ```
- Inspect `/stats` and `/debug/post/{id}` on the running server.
- Automated: `backend/tests/test_budget_and_queue.py`.

### Phase 2A / 2B.0: Local Observability Dashboard & Automatic Extension Session Auth
- Click **Open Dashboard** inside the Chrome extension popup (after saving `API_TOKEN` once) to verify passwordless navigation into `http://127.0.0.1:8765/dashboard` with an `HttpOnly` session cookie (`F5` refresh remains authenticated; **Log Out** revokes the session).
- Manual recovery: Open `http://127.0.0.1:8765/dashboard` directly and enter `LOCAL_API_TOKEN` into the recovery form; confirm **Overview** (including **AI Provider, Models & Rate Observability**, user-configured vs. observed limits, per-model breakdown, and recent provider call events), **All Posts** (platform-neutral listing, historical usage labels, thumbnail-vs-frames distinction, search/filters), **Processing Queue** (distinguishing **Cooldown / Quota Deferred** from **Retry Wait (Error Backoff)**), and **Post Inspector** (10-stage Pipeline Map, per-post provider calls, and confirm-gated **Re-analyze Post**) render accurately.
- Automated: `backend/tests/test_dashboard.py` (database counts, filters, pagination, legacy SQLite migration, stage persistence, bootstrap/cookie/CSRF/replay/Origin/Host security, historical vs. thumbnail-vs-frames accuracy, `provider_call_events` telemetry, and Node-executed frontend & extension handoff tests). Also runs on every PR via `.github/workflows/ci.yml`.

### Phase 2B.1 (2B.1.1 – 2B.1.4): Durable Containment, Leases, Incremental Checkpoints & Search Integrity
- **Guaranteed capture-only startup verification:** Set `ENABLE_BACKGROUND_WORKER=false` *before* launching uvicorn so pre-existing queued/retrying jobs remain undispatched on startup (`worker_disabled` override takes precedence over persisted pause state and blocks queue, `/debug/replay`, `/debug/fixtures/load?analyze=true`, CLI replay, and direct pipeline calls; clicking **Pause Analysis** after startup does not protect already-queued jobs during startup). Verify state via `/dashboard` (`Worker Disabled (ENV Override)`) or `GET /dashboard/api/worker/state`. To resume normal operation intentionally, set `ENABLE_BACKGROUND_WORKER=true`, restart uvicorn, and click **Resume Analysis** in `/dashboard` if manually paused.
- Verify capture-only startup & pause/resume containment across restarts, Gemini `RetryInfo`/`QuotaFailure`/`ErrorInfo` containment without exhausting `attempts`, worker lease ownership fencing & dry-run recovery (`recover_jobs.py`), single per-post ownership across replay/fixtures/worker, strict capture completeness & overlapping partial merge, material recapture invalidation (`analysis_stale`, `evidence_revision`), explicit search failure/timeout/rate-limit integrity (`unavailable`/`failed`/`partially_checked` never cached as `checked`/`completed`), and idempotent migrations on DB copies:
  - Automated: `backend/tests/test_phase2b1.py`, `test_phase2b1_1.py`, `test_phase2b1_2.py`, `test_phase2b1_3.py`, and `test_phase2b1_4.py`.

### Planned Verification Gates (Not Yet Implemented)
- **Phase 2B (Gemini-First Adaptive Multi-Model & Quota Manager):** Deterministic clock & mock tests for official Gemini model-list capability discovery, free-tier eligibility checks, task-complexity model selection, Gemini-to-Gemini `429` cooldown rotation vs. project-wide billing/key stop, shared persisted RPM/TPM/RPD headroom deferral, resumable pipeline stages on quota deferral without burning ordinary failure retries, and zero unwanted Ollama calls when Ollama is disabled.
- **Phase 2C (X/Twitter Capture & Platform-Neutral Organizer):** Representative X fixtures and tests covering normal posts, quoted posts, long-form articles, images, videos, GIFs, missing media, deleted/unavailable posts, canonical platform ID deduplication, and X CDN SSRF/pinned-IP rules.
