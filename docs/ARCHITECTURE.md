# Architecture (`saved-posts-organizer`)

## 1. Design Principles

1. **Capture first, analyze lazily:** Raw posts sent to `POST /posts/capture` are persisted immediately in SQLite with `status="pending_analysis"` before any network/AI work begins.
2. **Gemini-first, scoped budgets & swappable providers:** `LLMProvider` abstracts text and multimodal vision calls across `GeminiProvider` (default active provider), optional `OllamaProvider` (disabled by default via `OLLAMA_FALLBACK_ENABLED=false`; never auto-installed or probed), and `MockProvider`. `ProviderRouter` enforces monthly `MONTHLY_REQUEST_BUDGET` / `MONTHLY_TOKEN_BUDGET` strictly against cloud generation (`gemini`) while keeping local Ollama and offline mock telemetry observable separately, and handles HTTP `429` / unavailability cleanly via persistent queue backoff.
3. **Layer isolation, cloud privacy boundary & deterministic local personalization:** Caption/comments, OCR, visual frame descriptions, and speech/music classification are extracted independently. Before outbound Gemini or web-search calls, `backend/app/privacy.py` enforces `OutboundPrivacyPolicy` (excluding `user_note`, `user_reason`, `user_tags`, similar-post personal notes, post URLs, `@author` handles, signed media URLs, and commenter handles by default, minimizing comments, and redacting inline URLs/handles/emails). Personal annotations remain in SQLite, guide local embedding retrieval (`embeddings.py`) and local `choose_collection()` ranking deterministically after cloud analysis, and never leak into external prompts or search queries. Low confidence (`< CONFIDENCE_THRESHOLD`) routes the post to `needs_review`.
4. **Fact-check independence & search integrity:** Factual claims are evaluated in a separate pass with `ddgs`, strictly validating `http`/`https` source URLs and hostnames, handling `ddgs 9.16.1`'s exact `DDGSException("No results found.")` sentinel as `ok_empty`, never marking failed/malformed searches as `checked`, and deliberately excluding `user_note` and `user_reason` from both search queries and evaluation prompts.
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
- **Phase 2B.2.0 — Search Correctness, Scoped Budgets & Outbound Cloud Privacy Boundary (Implemented):**
  - **DDGS Search Correctness (`factcheck.py`):** Distinguishes `ddgs 9.16.1`'s exact `DDGSException("No results found.")` sentinel (`ok_empty` → `unverifiable`) from timeouts, HTTP `429`s, transport/upstream errors, and arbitrary error strings; enforces strict `http`/`https` URL & hostname validation, non-string field rejection, canonical URL deduplication, and `SearchOutcome` integrity.
  - **Provider-Scoped Budget Accounting (`budget.py`, `db.py`, `router.py`, `stats.py`, `dashboard.py`):** Isolates `MONTHLY_REQUEST_BUDGET` and `MONTHLY_TOKEN_BUDGET` enforcement to cloud generation (`gemini`), keeping local Ollama (`local_*`) and offline mock (`mock_*`) telemetry observable separately across `/stats` and `/dashboard/api/summary` while preserving all historical `usage_ledger` rows and higher-priority containment controls (`ENABLE_BACKGROUND_WORKER=false`, manual pause, suspensions).
  - **Centralized Outbound Cloud Privacy & Fact-Check Exclusion Semantics (`privacy.py`, `reconcile.py`, `factcheck.py`, `collections.py`, `runner.py`, `checkpoints.py`):**
    - Distinguishes four explicit privacy regimes (with conservative fallback on ambiguous metadata values):
      1. **`LOCAL_ONLY_MODE=true` (Global Local-Only):** Blocks all external cloud LLM calls, DuckDuckGo search (`skipped_local_only`), remote media downloads, and HuggingFace model downloads.
      2. **`CLOUD_ALLOW_MEDIA_UPLOAD=false` (Global Cloud Media Upload Restriction):** Withholds original images, video frames, audio, OCR text, transcripts, cached visual descriptions, and claims matching restricted media evidence from external services, while preserving local OCR/audio extraction on-device and allowing sanitized text captions.
      3. **Post-Level Sensitive Media (`sensitive_media`, `private_media`, `skip_cloud_media`, `#sensitive`, ambiguous flags):** Same strict withholding of raw media + all derived media evidence (including previously cached OCR/transcript/visual outputs, derived search queries, and outbound `similar_posts` derived context) from external APIs.
      4. **Post-Level Private Content (`is_private`, `private`, `#private`, `#confidential`, ambiguous privacy metadata):** Withholds the **entire** post (caption, comments, OCR, transcript, media, visual descriptions, claims, search queries, and `similar_posts` export) from external cloud LLMs and DuckDuckGo search (`skipped_privacy_restricted`), preferring local-only inference (`ollama` / `mock`) when active or settling cleanly into an honest `needs_review` + `cloud_privacy_restricted` state without silently falling back to cloud services.
    - Excludes `user_note`, `user_reason`, `user_tags`, similar-post personal annotations, post URLs, `@author` handles, commenter handles, and signed media URLs by default, minimizes comment slices, preserves local user annotations and derived evidence on-device, and applies local deterministic collection personalization (`choose_collection`) after analysis.
    - Fact-checking never emits `checked` when zero claims are evaluated (`skipped_privacy_restricted`, `skipped_unusable_query`, `skipped_local_only`, `not_applicable`, or `partially_checked` with `status='partial'` checkpoint when mixed with permanent exclusions, deleting checkpoints on transient errors), and bumps stage versions (`vision: "2"`, `reconcile: "3"`, `factcheck: "4"`) + embeds effective per-post privacy fingerprints in `config_fingerprint` so privacy changes safely invalidate downstream stages without leaking prior cached evidence.
  - **Durable Privacy Persistence, Atomic Edits & Concurrent Revocation Guards (`Phase 2B.2.0B` / `2B.2.0C`, Migration 5):**
    - `posts` persists durable `privacy_is_private`, `privacy_sensitive_media`, `privacy_source`, `privacy_revision`, and `analysis_privacy_revision` columns (backfilled cleanly from legacy `raw_captured_json`/`hashtags_json`/`user_tags_json` without modifying `raw_captured_json`).
    - Untrusted `POST /posts/capture` merges deep-merge nested `raw_captured` monotonically: missing, partial, engagement-only (`likes`), or incoming `false`/`public` flags never weaken existing restrictions. Explicit user relaxation requires authenticated `PATCH /posts/{id}` or `POST /posts/{id}/privacy` with `confirm_privacy_relaxation=true`.
    - `Database.apply_post_update_atomically()` executes field edits, tag-driven privacy transitions (including `#private`/`#sensitive` and normalized aliases), relaxation confirmation checks, collection creation, revision bumps, and `correction_history` in one SQLite `BEGIN IMMEDIATE` transaction so rejected edits leave zero partial writes.
    - `ensure_outbound_dispatch_authorized()` validates live job lease ownership, persisted `privacy_revision` and `evidence_revision`, target privacy state, and revision-pinned `similar_post_dependencies` (`[{post_id, privacy_revision, evidence_revision}]` with zero private source text in checkpoint metadata) immediately before every Gemini HTTP dispatch (`preflight_check`), `ddgs` search claim, fallback attempt, checkpoint reuse, and `publish_analysis_atomically()` without holding SQLite write locks across network I/O. Mid-run dependency revocation purges derived checkpoints (`reconcile`, `collection`, `factcheck`), preserves local OCR/audio/vision evidence, and safely recomputes once without restricted dependencies or settles in `needs_review`; mid-run material evidence changes abort stale dispatches before HTTP send and schedule follow-up reanalysis cleanly.
  - **Offline Gemini Model Catalog & Transactional Quota Ledger (`Phase 2B.2.1` / `2B.2.1A` / `2B.2.1B`, Migrations 6–8):**
    - `model_catalog` (`backend/app/providers/model_catalog.py`) separates known baseline model metadata (`verified=False`, `free_tier_eligible=False`, `verified_at=None`) from explicitly verified project-level eligibility, validates strict booleans/integers/identifiers, and always enforces the strictest applicable ceiling (`min()` across model, pool, project, and app limits). Unknown, unverified, paid, and unconfigured-quota models are excluded by default (`allow_unknown_limits=False`, capped via `gemini_unknown_quota_max_inflight` when explicitly opted in).
    - `quota_reservations`, `quota_pools`, and `quota_cooldowns` (`backend/app/providers/quota_ledger.py`) enforce short `BEGIN IMMEDIATE` transactional capacity reservations across four dimensions (**provider/project**, **shared pool**, **individual model**, and **application monthly budget**), measuring rolling 60s RPM/input-TPM from actual `dispatched_at`, binding a canonical immutable SHA-256 context (`bound_provider`, `bound_model_id`, `bound_quota_pool_id`, `bound_operation`, capability flags, automatically snapshotted post/dependency revisions, canonical sorted `similar_post_dependencies`, `job_lease`, token budgets, and `bound_context_hash`), revalidating pool/provider identity, capabilities, revisions, quotas, and cooldowns atomically at `mark_dispatched()` (cancelling stale or legacy incomplete undispatched reservations cleanly), enforcing strict state transitions without duplicate `usage_ledger` counting or SQLite write locks during HTTP I/O, and preserving conservative quota accounting across post-dispatch failures (`failed`) and timeouts (`unknown_outcome`).
- **Phase 2B.2.2 — Adaptive Gemini Model Pool, Switching & Backlog Recovery (Planned — Not Yet Enabled):**
  - Rank eligible models before atomic SQLite quota reservation; reserve capacity **only** for the selected model (`BEGIN IMMEDIATE`).
  - Separate input **TPM** accounting from total token consumption, and explicitly track uncertain token/request consumption after post-dispatch timeouts or worker crashes.
  - Enforce conservative **rolling-window** rate controls (`60s` sliding window + Pacific Time midnight reset) to prevent fixed minute-boundary bursts.
  - Treat model quota pool independence as **unverified** unless supported by reliable API/error evidence; block deprecated auto-routing aliases (`gemini-2.5-flash` / `gemini-2.5-pro`).
  - Never classify daily quota exhaustion solely from `RetryInfo.retryDelay` duration, and prevent unconfigured unknown-quota pacing from assuming an undocumented safe provider rate.
  - Record exact model provenance independently from compatible-stage `config_fingerprint` values so routine model switching does not invalidate unrelated healthy checkpoints.
  - Exclude Gemma (`gemma-3-27b-it`) from initial adaptive routing and keep `collections.py` deterministic on-device (no dedicated LLM call).
  - Benchmark combined single-call multimodal analysis for simple posts against the existing two-call (`vision` + `reconcile`) pipeline before changing production execution.
  - Isolate backlog recovery batches (`recovery_batch_id`) from live capture/reanalyze priority queues, respect existing monthly budgets until raised explicitly by the user, and calculate recovery size by **distinct eligible `post_id`s** (`674` queued + `12` retry-wait + `1` stranded running + `429` quota-recoverable rows covering `398` distinct failed posts = **`1,085` unique posts**; preliminary historical Gemini sample: `15` calls / `30,441` tokens ≈ `2,029` tokens/call, not a guaranteed future average).
- **Phase 2C — First-Class X/Twitter & Cross-Platform Organizer Foundation (Planned):**
  - Currently capture is **Instagram-only**; `platform` and API/dashboard structures stay platform-neutral so Phase 2C can add an isolated X capture adapter (user-visible bookmarks, canonical platform post IDs rather than overloading Instagram `shortcode`, quotes/articles/GIFs/videos via the existing SSRF-hardened pinned-IP media pipeline) alongside XSaved-inspired Inbox/Unfiled views, multi-folder tags, search/filters, export/backup, and undo.
