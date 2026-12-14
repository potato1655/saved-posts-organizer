# Architecture (`saved-posts-organizer`)

## 1. Design Principles

1. **Capture first, analyze lazily:** Raw posts sent to `POST /posts/capture` are persisted immediately in SQLite with `status="pending_analysis"` before any network/AI work begins.
2. **Gemini-first & swappable providers:** `LLMProvider` abstracts text and multimodal vision calls across `GeminiProvider` (default active provider), optional `OllamaProvider` (disabled by default via `OLLAMA_FALLBACK_ENABLED=false`; never auto-installed or probed), and `MockProvider`. `ProviderRouter` enforces monthly budget caps and handles HTTP `429` / unavailability cleanly via persistent queue backoff.
3. **Layer isolation & reconciliation:** Caption/comments, OCR, visual frame descriptions, and speech/music classification are extracted independently and then reconciled by a single structured LLM call. Low confidence (`< CONFIDENCE_THRESHOLD`) routes the post to `needs_review`.
4. **Fact-check independence:** Factual claims are evaluated in a separate pass with web search (`ddgs`), deliberately excluding `user_note` and `user_reason` so user opinions never bias verification.
5. **Semi-automatic safety:** The extension never auto-scrolls, never bulk-clicks, enforces human-like delays (`400–1100ms`), and only moves a post after an explicit click on **Confirm Move**, bounded by `DAILY_MOVE_CAP`.
6. **Selector isolation:** Every Instagram DOM selector lives exclusively in `extension/config/selectors.js`.

---

## 2. Data Model (SQLite)

Defined in `backend/app/db.py`:

- **`posts`**:
  - Identity & capture: `id`, `url` (unique), `platform`, `shortcode`, `author`, `caption`, `hashtags_json`, `posted_at`, `top_comments_json`, `media_urls_json`, `media_type`, `raw_captured_json`
  - Extracted signals: `media_paths_json`, `extracted_text`, `ocr_text`, `transcript`, `audio_classification`, `visual_descriptions_json`
  - Reconciled AI output: `ai_summary`, `about`, `tags_json`, `content_type`, `why_saved`, `claims_json`, `fact_check_json`, `fact_check_status`, `signals_mismatch`, `signals_mismatch_reason`, `confidence`, `suggested_collection`
  - User edits & move state: `user_note`, `user_reason`, `user_tags_json`, `final_collection`, `move_confirmed`, `moved_at`
  - Lifecycle, observability & vectors: `status` (`pending_analysis`, `analyzing`, `analyzed`, `needs_review`, `failed`), `unavailable_layers_json`, `analysis_progress_json` (10-stage persisted stage map), `last_error`, `embedding_json`, `created_at`, `updated_at`, `analyzed_at`
- **`correction_history`**: Versioned (`version`) snapshots of `previous_json` and `updated_json`, plus `user_note`, `user_reason`, `user_tags_json`, `final_collection`, `created_at`.
- **`collections`**: Known Instagram and user-created collections (`name`, `is_existing_instagram`).
- **`analysis_jobs`**: Persistent job queue (`post_id`, `job_type`, `status`, `attempts`, `max_attempts`, `next_run_at`, `last_error`).
- **`usage_ledger`**: Tracks monthly LLM `requests_count` & `tokens_used` and daily `move_post` counts.
- **`provider_call_events`**: Durable sanitized per-call telemetry (`post_id`, `operation`, `provider`, `model_id`, `outcome`, `duration_ms`, `actual_tokens`, `estimated_input_tokens`, `error_category`, `http_status`, `retry_after_seconds`, `used_fallback`, `sanitized_error`, `created_at`). Never stores raw prompts, private notes, API keys, or authorization headers.
- **`dashboard_bootstrap_tokens`** & **`dashboard_sessions`**: Stores SHA-256 hashes of short-lived (60s) single-use bootstrap tokens and 12-hour `HttpOnly` dashboard session tokens alongside session-bound `csrf_token` values.
- **`post_vectors`** (optional virtual table): `sqlite-vec` `vec0` index synced whenever post embeddings are updated.

---

## 3. Pipeline Stages

1. **Media Caching & Decoding (`backend/app/pipeline/media.py`)**
   - Reuses validated existing cached files in `MEDIA_CACHE_DIR/{post_id}/` when present; in `LOCAL_ONLY_MODE=true`, never performs outbound HTTP downloads and records missing/invalid layers in `unavailable_layers`.
   - Browser-only `blob:` / `data:` references (such as Reel MSE streams) are filtered at capture time and recorded in `raw_captured.unsupported_media`; when a Reel has only a thumbnail and no video file, `thumbnail_only`, `video_frames`, `audio_classification`, and `audio_transcription` are marked unavailable while thumbnail OCR/vision proceeds. (A video file that legitimately has no audio stream is not marked unavailable.)
   - When downloading remote media, enforces fail-closed `MEDIA_ALLOWED_HOST_SUFFIXES`, public-IP DNS validation, `PinnedHTTPTransport` (`httpcore.ConnectionPool` + `PinnedPublicIPBackend` connection-level IP pinning preserving TLS SNI/certificate verification and `Host` headers), per-redirect validation, byte size caps, and `Content-Type` + magic-byte signature validation.
   - For videos/Reels, uses PyAV (`av`) to sample `FRAME_SAMPLE_MIN..FRAME_SAMPLE_MAX` frames scaled by duration and extract a 16kHz mono WAV track.
   - For carousels, includes every captured slide image.
2. **On-Screen Text OCR (`backend/app/pipeline/ocr.py`)**
   - Runs `rapidocr-onnxruntime` (or Tesseract if configured/available) across all images/slides/frames and deduplicates repeated lines across frames.
3. **Audio Classification & Gated STT (`backend/app/pipeline/audio.py`)**
   - Checks metadata cues (e.g., trending song markers) and waveform envelope/speech-band characteristics (`classify_audio_waveform`).
   - Tags music-only tracks as `background_music` and skips transcription so lyrics are never treated as post content.
   - Transcribes via `faster-whisper` only when `speech` or `mixed` is detected.
4. **Visual Description & Reconciliation (`backend/app/pipeline/reconcile.py`)**
   - Vision model describes images/slides/frames in batches of up to 4.
   - Retrieves top 3–5 similar past posts and their corrections (`backend/app/pipeline/embeddings.py`).
   - Single LLM reconciliation call outputs structured JSON (`about`, `content_type`, `summary`, `tags`, `claims`, `why_saved`, `suggested_collection`, `confidence`, `signals_mismatch`, `signals_mismatch_reason`).
5. **Collection Selection (`backend/app/pipeline/collections.py`)**
   - Matches existing collections first (exact match -> similar-post majority vote -> token overlap) and proposes a new collection only when nothing fits.
6. **Fact-Checking (`backend/app/pipeline/factcheck.py`)**
   - Filters out opinions; queries `ddgs` for each checkable claim; evaluates sources with the LLM without passing user notes; outputs `supported` / `disputed` / `unverifiable` with source links.

---

## 4. Debuggability

- Structured single-line JSON logs with `stage` and `post_id` fields (`backend/app/logging_setup.py`).
- **Local Dashboard & Pipeline Progress (`backend/app/routes/dashboard.py`, `backend/app/pipeline/progress.py`, `backend/app/dashboard/`):**
  - Instruments 10 explicit stages (`capture`, `media`, `ocr`, `audio`, `vision`, `similar_posts`, `reconcile`, `collection`, `factcheck`, `finalize`) persisted in `posts.analysis_progress_json` using statuses `pending`, `running`, `completed`, `partial`, `skipped`, `unavailable`, and `failed`.
  - Serves offline HTML/CSS/vanilla-JS assets at `GET /dashboard` and `GET /dashboard/assets/{asset_name}`.
  - Protected API at `GET /dashboard/api/summary`, `GET /dashboard/api/posts`, `GET /dashboard/api/posts/{post_id}`, `GET /dashboard/api/posts/{post_id}/thumbnail`, `POST /dashboard/api/posts/{post_id}/reanalyze`, and `GET /dashboard/api/jobs`. Accepts either an `HttpOnly; SameSite=Lax; Path=/dashboard` cookie established via single-use extension bootstrap (`POST /dashboard/auth/bootstrap` -> `extension/popup/dashboard_handoff.html` POST -> `POST /dashboard/auth/exchange`) with mandatory `X-CSRF-Token` and local `Origin`/`Host` validation on mutations, or manual `Authorization: Bearer` recovery. Never puts tokens in URLs or exposes the permanent `API_TOKEN` to dashboard JavaScript.
  - Exposes provider/model telemetry separating **application budget**, **locally observed usage windows** (1m / today UTC / month), **user-configured provider limits** (`GEMINI_RPM_LIMIT`, `GEMINI_TPM_LIMIT`, `GEMINI_RPD_LIMIT`), and **sanitized provider errors / active queue cooldowns**.
- `DEBUG_MODE=true` persists per-post artifacts (`frames.json`, `ocr.txt`, `ocr_per_image.json`, `audio.json`, `transcript.txt`, `visual_descriptions.json`, `reconcile_raw.json`, `pipeline_trace.json`) under `DEBUG_OUTPUT_DIR/{post_id}/`.
- Inspect any post via `GET /debug/post/{id}`, replay via `POST /debug/replay/{id}`, or run `python backend/scripts/replay_post.py --post-id <id>`.

---

## 5. Phase 2B.1 Implemented Resilience & Planned Architecture Extensions

- **Phase 2B.1 — Persistent Checkpoints, Pause/Resume, Leases & Basic Provider Containment (Implemented):**
  - **Worker Controls & Containment:** `worker_control_state` persists `analysis_paused` across restarts (`POST /dashboard/api/worker/pause`, `POST /dashboard/api/worker/resume` with CSRF protection), overridden unconditionally when `ENABLE_BACKGROUND_WORKER=false`. `GeminiProvider` parses `google.rpc.RetryInfo.retryDelay`, `QuotaFailure` daily/minute IDs, and `ErrorInfo` reasons, persisting `provider_suspensions` (`daily_quota_exhausted`, `rate_limit`, `auth_error`, `billing_or_permission`, `model_invalid`, `service_overload`) so unrelated queued posts wait instead of exhausting ordinary job `attempts` (`deferrals_count` tracked separately).
  - **Leases & Dry-Run Recovery:** `analysis_jobs` enforces at most one active job (`queued`/`retry_wait`/`running`) via conflict-checked partial unique index `idx_jobs_one_active_per_post`, tracks `worker_id`/`lease_expires_at`/`heartbeat_at`, and exposes read-only dry-run reports via `GET /dashboard/api/recovery/dry-run` and `backend/scripts/recover_jobs.py`.
  - **Decoupled Checkpoints, Content-Hashed Media & Atomic Publish:** `analysis_stage_checkpoints` persists fingerprinted outputs for `media_retrieval`, `video_frames`, `audio_extraction`, `ocr`, `audio_analysis`, `vision`, `reconcile`, `collection`, `factcheck`, and `embedding` (`frame_sample_*` changes never invalidate audio extraction/transcription; caption/note edits never invalidate OCR/vision/audio). `media_assets` tracks query-sensitive canonical URL hashes + SHA-256 digests, `upsert_captured_post` uses provenance/completeness rules so weaker grid cards never overwrite richer captures, `begin_reanalysis_snapshot` preserves `previous_analysis_json`, and `publish_analysis_atomically` never overwrites user-owned fields (`edit_revision`).
- **Phase 2B.2 — Gemini-First Adaptive Multi-Model Pool & Proactive Quota Manager (Planned):**
  - Provider-level circuit breaker, model-level cooldowns, and project-wide billing/credential pause controls (stopping unrelated queued posts from hammering an exhausted model every 2 seconds, while parsing `google.rpc.RetryInfo` `retryDelay` cleanly).
  - Replace single `GEMINI_MODEL` reliance with a capability-validated pool of explicitly free-tier-eligible Gemini models, shared persisted proactive RPM/TPM/RPD headroom reservations, separate quota deferral tracking (never exhausting ordinary job retries), automatic resumption when temporary restrictions expire, and dashboard observability for pause/suspension reasons, quota-waiting vs. recoverable failed jobs, and attempts vs. deferrals. Ollama remains optional and disabled by default.
- **Phase 2C — First-Class X/Twitter & Cross-Platform Organizer Foundation (Planned):**
  - Currently capture is **Instagram-only**; `platform` and API/dashboard structures stay platform-neutral so Phase 2C can add an isolated X capture adapter (user-visible bookmarks, canonical platform post IDs rather than overloading Instagram `shortcode`, quotes/articles/GIFs/videos via the existing SSRF-hardened pinned-IP media pipeline) alongside XSaved-inspired Inbox/Unfiled views, multi-folder tags, search/filters, export/backup, and undo.
