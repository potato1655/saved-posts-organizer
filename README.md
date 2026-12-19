# saved-posts-organizer

A local-first Chrome extension (Manifest V3) and Python/FastAPI backend that analyzes your saved Instagram posts across every layer (caption, comments, OCR, video frames/carousels, audio classification & speech), suggests collections, fact-checks checkable claims, and lets you add personal notes and corrections.

> [!WARNING]
> **Gemini Free Tier Privacy Notice:** If you use the Google Gemini API free tier as your primary provider, Google's terms state that prompts, media, and outputs submitted on the free tier may be used for product improvement and model training. Avoid sending sensitive/private content through the free tier.
>
> **Local LLM vs. Fully Offline (`LOCAL_ONLY_MODE`):** Setting `LLM_PROVIDER=ollama` keeps LLM inference on your machine if `OLLAMA_BASE_URL` is local, **but** by default the app can still query DuckDuckGo for fact-checking, download remote Instagram media URLs, and fetch initial model weights from HuggingFace (`faster-whisper`, `sentence-transformers`). To enforce **offline / zero outbound network operation** (using only pre-cached models or the hash-embedding fallback, reusing already-cached media files without network calls, rejecting non-loopback `OLLAMA_BASE_URL` endpoints, and disabling Gemini, DuckDuckGo search, remote media downloads, and automatic model downloads), set **both** `LLM_PROVIDER=ollama` and `LOCAL_ONLY_MODE=true`.

---

## Features

- **Capture on Saved tab & Save click:** Extracts caption, author, hashtags, timestamp, top comments, and image/carousel/video URLs via isolated selectors in `extension/config/selectors.js`.
- **Per-post overlay panel:** Displays AI summary, tags, *"why you probably saved this"*, suggested collection, fact-check status + sources, and a **Signals Mismatch** flag when caption, comments, OCR, visuals, or speech disagree.
- **Notes & correction loop:** Edit reason, personal note, tags, and collection, then click **Re-analyze**. Every edit is stored in `correction_history` with version numbers, and local embeddings retrieve your 3–5 most similar past posts/corrections as few-shot examples.
- **Semi-automatic confirm-to-move:** Never auto-scrolls, never bulk-clicks, and moves a post into an Instagram collection **only** after you click **Confirm Move**, with human-like delays and a daily move cap.
- **Multi-layer analysis pipeline:**
  - Caption, hashtags, and top comments
  - On-screen text OCR (`rapidocr-onnxruntime` or Tesseract)
  - Video/Reel frame sampling (more frames for longer videos) + all carousel slides described via vision model
  - Audio classification (`speech` vs. `background_music`) — trending songs are tagged `background_music` and lyrics are **not** transcribed as post content; `faster-whisper` runs only when speech is detected
  - Single LLM reconciliation pass producing structured JSON; low confidence (`< 0.55`) routes to `needs_review`
- **Independent fact-check pass:** Extracts checkable factual claims (ignoring opinions), searches the web via DuckDuckGo (`ddgs`), and labels claims `supported`, `disputed`, or `unverifiable` with source links. Personal notes never override fact-checking; both views are displayed.
- **Resilient queue & budget caps:** Persistent SQLite job queue with exponential backoff on `429`/quota errors, Gemini-first default configuration (Ollama disabled by default unless explicitly opted in), and configurable monthly request/token budget caps.
- **Local Analysis & Queue Observatory (`/dashboard`):** Standalone offline web dashboard served by FastAPI (`http://127.0.0.1:8765/dashboard`) with 4 views (**Overview**, **All Posts**, **Processing Queue**, and **Post Inspector**), persisted 10-stage per-post pipeline progress, live polling every 2.5 seconds, `sessionStorage` Bearer authentication, and confirm-gated per-post re-analysis.

---

## Architecture Overview

```
Instagram.com (Chrome MV3 Extension)
  ├── config/selectors.js   (isolated DOM selectors)
  ├── content/extractor.js  (Saved tab + Save click capture)
  ├── content/overlay.js    (per-post panel, edits, Re-analyze, Confirm Move)
  ├── content/mover.js      (semi-automatic confirm-only mover + human delays)
  └── background/service_worker.js
            │
            ▼  HTTP (http://127.0.0.1:8765)
Local FastAPI Backend (backend/)
  ├── Immediate raw persistence in SQLite (status: pending_analysis)
  ├── Persistent QueueWorker with exponential backoff
  ├── Analysis Pipeline:
  │     Media Cache + PyAV Frames/Audio
  │       ├── OCR (RapidOCR / Tesseract)
  │       ├── Audio Classifier + Gated faster-whisper
  │       ├── Vision Model (Gemini / Ollama)
  │       ├── Embeddings + sqlite-vec Similar Posts
  │       ├── Reconciliation LLM Call -> JSON / needs_review
  │       └── Fact-Check Pass (ddgs + source citations)
  ├── /dashboard & /dashboard/api/*  (local web UI + Bearer-protected telemetry)
  └── /debug/post/{id}, /debug/replay/{id}, /stats
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design and data model.

---

## Setup & Run Steps

### 1. Backend Setup (Python 3.11+)

```powershell
# From the repository root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

Copy `.env.example` to `.env` and configure your keys/settings:

```powershell
Copy-Item .env.example .env
```

Key `.env` options:
- `API_TOKEN`: Local API authentication token required on all `/posts`, `/collections`, `/stats`, and `/debug` endpoints. If left blank, the backend auto-generates a random token into `backend/data/.api_token` on startup.
- `ALLOWED_ORIGINS`: Optional JSON list of allowed `chrome-extension://<id>` origins (defaults to matching `chrome-extension://[a-p]{32}`).
- `GEMINI_API_KEY`: Your Gemini API key (free tier), sent via the `x-goog-api-key` header.
- `GEMINI_RPM_LIMIT` / `GEMINI_TPM_LIMIT` / `GEMINI_RPD_LIMIT`: Optional Google AI Studio quota ceilings entered by you for honest comparison against locally observed usage in `/dashboard` (leave blank if unknown; the dashboard never invents Google limits).
- `LLM_PROVIDER`: `gemini` (**default**, Gemini cloud free tier; no Ollama required), `auto` (only uses Ollama fallback if `OLLAMA_FALLBACK_ENABLED=true`), `ollama` (optional explicit local LLM), or `mock` (offline deterministic testing).
- `OLLAMA_FALLBACK_ENABLED`: `false` (**default**). Keep `false` unless you explicitly install and run Ollama locally; the app never probes, installs, or starts Ollama automatically.
- `LOCAL_ONLY_MODE`: `false` (default) or `true` to enforce loopback-only `OLLAMA_BASE_URL` (`127.0.0.1`, `::1`, or loopback `localhost`), reuse only already-cached validated media files, and disable Gemini cloud calls, DuckDuckGo fact-check searches, remote media downloads, and automatic HuggingFace model downloads (requires local models to be pre-downloaded if using Ollama/Whisper/SentenceTransformers).
- `MEDIA_ALLOWED_HOST_SUFFIXES`: JSON list of allowed CDN hostname suffixes for remote media downloads (defaults to `["cdninstagram.com","fbcdn.net","instagram.com"]`). Cannot be empty (fails closed).
- `MONTHLY_REQUEST_BUDGET` / `MONTHLY_TOKEN_BUDGET`: Monthly API usage caps.
- `DAILY_MOVE_CAP`: Daily confirm-to-move limit (default `25`).
- `ENABLE_BACKGROUND_WORKER`: `true` (default) or `false`. Must be set to `false` **before** startup for guaranteed capture-only mode (hard override that blocks all queue and manual/debug AI dispatches regardless of persisted pause state).
- `DEBUG_MODE`: `false` (default). Set to `true` only when troubleshooting to save intermediate frames, OCR text, transcript, and raw LLM JSON under `backend/data/debug_output/{post_id}/`.

Run the local backend (or double-click [start-backend.bat](start-backend.bat)):

```powershell
cd backend
..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8765 --reload
```

**Guaranteed capture-only startup (zero AI dispatches):**

If you want to capture new Instagram posts, browse the dashboard, edit notes, and inspect dry-run recovery telemetry with **guaranteed zero Gemini/provider calls**:
1. Set `ENABLE_BACKGROUND_WORKER=false` in `.env` (or in your shell environment) **before** starting uvicorn.
   - **Why clicking Pause Analysis after startup is NOT enough:** If `ENABLE_BACKGROUND_WORKER=true`, the background worker thread starts during FastAPI lifespan and can claim pre-existing `queued` or `retry_wait` jobs and dispatch a provider call immediately before your first `/dashboard` click arrives.
2. **Containment precedence (evaluated in order across queue, debug replay, fixtures, and direct pipeline paths):**
   1. **Hard worker-disable override (`ENABLE_BACKGROUND_WORKER=false`)**: Unconditionally blocks all AI dispatches even if **Resume Analysis** was previously clicked or persisted in SQLite.
   2. **Persisted manual pause (`worker_control_state.analysis_paused`)**: Controlled via **Pause Analysis** / **Resume Analysis** inside `/dashboard` and persisted across restarts while `ENABLE_BACKGROUND_WORKER=true`.
   3. **Provider suspension (`provider_suspensions`)**: Automatically blocks affected cloud dispatches on quota exhaustion (`429`), invalid credentials, or billing/model errors until cooldown expiry or explicit clearance.
   4. **Normal operation**: Enabled, unpaused, and no active blocking suspension.
3. **Verify safe processing state (without dispatching jobs):**
   - Check `/dashboard` **Overview** for the processing pill **`Worker Disabled (ENV Override)`** (`dispatch_allowed: false`), or query `GET /dashboard/api/worker/state` (authenticated) alongside `GET /health`. Capture (`POST /posts/capture`) continues storing raw posts and queuing jobs safely with zero AI dispatch.
4. **Inspect queued, interrupted, and recoverable failed jobs safely without mutating your database:**

```powershell
cd backend
..\.venv\Scripts\python.exe scripts\recover_jobs.py
```

5. **Return to normal analysis operation intentionally:**
   - Remove or change `ENABLE_BACKGROUND_WORKER=false` to `ENABLE_BACKGROUND_WORKER=true`, inspect `/dashboard` (click **Resume Analysis** if manually paused, and clear any resolved provider suspensions), then restart uvicorn.

Verify health and open the local dashboard:
- Open `http://127.0.0.1:8765/health` (or `http://127.0.0.1:8765/docs` for OpenAPI Swagger UI).
- **Recommended automatic dashboard login:** After saving your token once in the Chrome extension popup, click **Open Dashboard** inside the extension popup. The extension exchanges a single-use 60-second bootstrap token via an internal POST handoff for an `HttpOnly`, `SameSite=Lax`, `Path=/dashboard` session cookie (with CSRF protection on mutations), opening `http://127.0.0.1:8765/dashboard` already signed in without copying the token or placing credentials in URLs or browser history.
- **Manual recovery login:** Opening `http://127.0.0.1:8765/dashboard` directly still supports pasting your `API_TOKEN` into tab-scoped `sessionStorage`. Click **Log Out** to revoke the session cookie or clear the token.

### 2. Load the Chrome Extension (Manifest V3)

1. Open Chrome and navigate to `chrome://extensions/`.
2. Enable **Developer mode** (toggle in the top-right corner).
3. Click **Load unpacked**.
4. Select the `extension/` folder inside this repository.
5. Pin **Saved Posts Organizer**, click its icon, paste the local API token from `.env` (or `backend/data/.api_token`) into **Local API Token**, click **Save Settings**, and verify `Backend: OK | Auth: Token set`.
6. Visit `https://www.instagram.com/` (your **Saved** tab or click **Save** on any post) to see the overlay.

### 3. Testing Without Hitting Instagram (Fixtures & Replay)

```powershell
cd backend
..\.venv\Scripts\python.exe scripts\replay_post.py --load-fixtures --analyze-all --provider mock
```

Or run the automated backend test suite:

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -v
```

See [TESTING.md](TESTING.md) for milestone verification instructions and [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) for tracked limitations and backlog items.

---

## Known Limitations

1. **Instagram DOM volatility:** Instagram frequently changes class names, modal structures, and obfuscated markup. All selectors are isolated in `extension/config/selectors.js`, so broken extraction or collection-picker UI clicks only require updating that file.
2. **Signed/expiring Instagram CDN media URLs:** Image and video URLs captured from Instagram pages often include temporary auth tokens (`oe=...`). If a job sits queued for many hours before running, media download may fail unless re-captured from the browser.
3. **Private / DRM / `blob:` Reel video URLs & CDN allowlist:** Direct HTTP downloads from Python do not carry your browser cookies, and Instagram Reels frequently use browser-scoped `blob:` MediaSource URLs in `<video>` elements. The extension strips `blob:`/`data:` references from `media_urls` (recording them in `unsupported_media`) so text metadata and any `https:` thumbnail still capture cleanly, and marks `thumbnail_only`, `video_frames`, `audio_classification`, and `audio_transcription` as unavailable rather than claiming complete video analysis. Remote downloads are restricted to `MEDIA_ALLOWED_HOST_SUFFIXES` (fail-closed) via `PinnedHTTPTransport` (`httpcore.ConnectionPool` with `PinnedPublicIPBackend`), TLS verification (`trust_env=False`), and magic-byte validation.
4. **Confirm-to-move UI assistance:** Instagram's collection picker dialog varies across desktop layouts (feed vs. Saved modal vs. Reel viewer). If the UI option cannot be clicked automatically after you press **Confirm Move**, the backend still records your confirmed `final_collection` and increments the daily cap counter, while prompting you to select it in Instagram's native picker if needed.
5. **Local embedding fallback vs. `sentence-transformers`:** `sentence-transformers` is listed in `backend/requirements.txt` for semantic embeddings (`BAAI/bge-small-en-v1.5`), and requires PyTorch + first-run model download (~130 MB). If `sentence-transformers` is not installed or offline, the backend automatically falls back to a deterministic 384-dim feature-hashing embedder (`EMBEDDING_BACKEND=hash`) so local similarity retrieval still works without errors.
6. **Live external integrations in CI:** Automated tests verify Gemini, Ollama, Whisper, and DuckDuckGo behavior using `httpx.MockTransport` and injected stubs; live Gemini API, live Ollama server, and live `instagram.com` DOM interactions require your own keys/local Ollama/browser session.
7. **Cloud privacy & derived-evidence boundaries:** Four distinct privacy controls govern external dispatches conservatively:
   - `LOCAL_ONLY_MODE=true` blocks **all** external LLM, search, media download, and model download requests.
   - `CLOUD_ALLOW_MEDIA_UPLOAD=false` or post-level `sensitive_media` / `#sensitive` flags withhold **both** original media (images/frames/audio) **and** derived evidence (OCR text, transcripts, cached visual descriptions, search queries derived from restricted evidence, and outbound `similar_posts` derived context) from external APIs while preserving extracted evidence locally.
   - Post-level `#private` / `is_private` flags (and ambiguous privacy classifications) withhold the **entire** post from external cloud LLMs and DuckDuckGo search (preferring local-only operation or entering an honest `needs_review` privacy-restricted state).
   - By default, outbound calls exclude `user_note`, `user_reason`, `user_tags`, similar-post personal annotations, post URLs, `@author` / commenter handles, and signed media URLs. Regex redaction scrubs URLs, emails, and `@handles`, **but cannot automatically redact unformatted personal names in public captions or sensitive pixels/text inside images when media upload is enabled** — use `LOCAL_ONLY_MODE=true`, `CLOUD_ALLOW_MEDIA_UPLOAD=false`, or `#private` / `sensitive_media` tags for sensitive content.
8. **Current platform support:** The browser capture extension is **Instagram-only** today (`instagram.com`); X (Twitter) capture is planned for **Phase 2C** and not yet implemented.

---

## Product Roadmap & Implementation Status

| Phase | Scope | Status |
| --- | --- | --- |
| **Phase 1 / 1.1 / 1.2** | Bearer local API auth, restricted CORS, `x-goog-api-key` Gemini header, SSRF + `PinnedHTTPTransport` connection IP pinning, fail-closed CDN allowlist, `LOCAL_ONLY_MODE` loopback enforcement & cached media reuse, `blob:` Reel metadata preservation & thumbnail-only layer flags | Implemented & automated-tested |
| **Phase 2A / 2B.0** | Local web dashboard (`http://127.0.0.1:8765/dashboard`), extension-triggered `HttpOnly` cookie session bootstrap + CSRF-protected mutations, Gemini-first default provider (`LLM_PROVIDER=gemini`, `OLLAMA_FALLBACK_ENABLED=false`), 10-stage persisted pipeline progress (`analysis_progress_json`), sanitized `provider_call_events` ledger, honest 4-part quota/cooldown telemetry, and GitHub Actions CI | Implemented & automated-tested *(live interactive Chrome walkthrough pending)* |
| **Phase 2B.1** | Durable Pause/Resume Analysis controls, `ENABLE_BACKGROUND_WORKER=false` hard capture-only override, Gemini `RetryInfo`/`QuotaFailure` error classification & persistent provider/model failure containment without burning retries, durable worker leases & dry-run stale-lease recovery (`scripts/recover_jobs.py`), duplicate active-job prevention, decoupled stage checkpoints (`media_retrieval`, `video_frames`, `audio_extraction`, `ocr`, `audio_analysis`, `vision`, `reconcile`, `collection`, `factcheck`, `embedding`), content-addressed `media_assets` hashing, provenance-aware merge rules, and atomic publish preserving previous analysis & concurrent user edits | **Implemented & automated-tested** |
| **Phase 2B.2.0** | `ddgs 9.16.1` exact `No results found.` classification & strict URL/field search validation, cloud-scoped monthly budget accounting separating Gemini vs. Ollama/mock usage across `/stats` and `/dashboard`, centralized outbound cloud privacy boundary excluding personal notes/reasons/identifying metadata (`app/privacy.py`) with local deterministic personalization, and updated Phase 2B.2 architectural revisions | **Implemented & automated-tested** |
| **Phase 2B.2** | Adaptive Gemini model pool (excluding Gemma initially; deterministic `collections.py`; multimodal benchmark for simple posts), rank-before-reserve atomic SQLite quota engine with rolling windows & separate input TPM vs. total token tracking, uncertain timeout/crash consumption tracking, independent provenance vs. stage fingerprints, and isolated canary backlog recovery (`1,085` distinct eligible posts) | **Planned (architecture approved with revisions)** |
| **Phase 2B.3** | Bounded-memory streaming video decoding, adaptive scene/text frame selection, temporal sequence context across frames/OCR/transcripts, and optional privacy-gated native Gemini video understanding + dashboard evidence/cache reuse inspector | **Planned (not yet implemented)** |
| **Phase 2C** | First-class **X (Twitter)** capture adapter (isolated selectors, user-visible bookmarks without auto-scrolling or password storage, canonical platform post IDs, quotes/articles/media/GIFs/videos via hardened media cache, X fixtures/tests) & XSaved-inspired platform-neutral organizer enhancements (Inbox/Unfiled view, keyword & exact-phrase search, multi-folder tags, cross-platform filters, export/backup, undo) | **Planned (not yet implemented)** |
