# Known Issues & Backlog

This document tracks verified remaining limitations and pending engineering work, separated by whether an item is an active limitation or scheduled for an upcoming phase.

## Current Limitations (Phase 2B.1)

1. **Instagram DOM volatility:** Selectors are isolated in `extension/config/selectors.js`, so layout updates on `instagram.com` require updating that configuration file and reloading the extension.
2. **Incomplete Instagram Saved grid, carousel & `blob:` Reel captures:**
   - `/saved/` grid tiles only contain tile thumbnails (`img.src`) and `img.alt`, omitting full captions, authors, comments, carousel slides 2..N, and video streams. (Phase 2B.1 now prevents later weak grid captures from overwriting already-captured richer single-post data.)
   - Carousel slides 2..N and lazy-loaded media are not walked automatically yet; desktop `/reels/` views often lack `<article>` wrappers (`overlay.js` falls back to bare URL metadata on Save clicks).
   - Instagram `<video>` elements frequently expose browser-scoped `blob:` MediaSource URLs (`extractor.js` filters unsupported URLs into `unsupported_media`); backend direct HTTP downloads cannot fetch `blob:` streams, so thumbnail-only Reels are marked `thumbnail_only`, `video_frames`, `audio_classification`, `audio_transcription` unavailable rather than claiming complete Reel analysis. Controlled dedicated-tab capture recovery is planned post-2B.1.
3. **Browser verification scope:** Headless Chromium/Edge (`--load-extension`) + CDP and the interactive `browser` subagent verified **Open Dashboard** popup authentication and all 4 Phase 2A dashboard views. Live `instagram.com` DOM extraction in branded Chrome and manual clicking of the new Phase 2B.1 dashboard Pause/Resume UI controls remain verified via API/controller unit tests rather than a new interactive desktop Chrome session.
4. **Historical pre-2B.1 failed jobs & stranded job recovery pending approval:** An existing local database (`backend/data/saved_posts.db` with `1` stranded running job `#194` and `429` provider-429 failed jobs out of `453` total failed) was inspected strictly read-only via `backend/scripts/recover_jobs.py`; no bulk requeue/recovery of historical failed jobs has been executed on production data.
5. **Single active Gemini model & reactive containment until Phase 2B.2:** Phase 2B.1 parses `RetryInfo`/`QuotaFailure`, suspends dispatches on exhausted daily quota/auth/billing/model errors without burning retries, and exposes Pause/Resume controls; multi-model Gemini-to-Gemini rotation, model catalog discovery, and proactive RPM/TPM/RPD headroom reservations remain scheduled for **Phase 2B.2**.
6. **Confirm-to-move UI assistance:** Instagram's native collection picker dialog varies across desktop layouts; if automatic UI clicking fails after user confirmation, the backend still records `final_collection` and increments `daily_move_cap` while notifying the user. *(Move confirmation/outcome separation hardening remains in backlog.)*
7. **Platform support:** Capture is currently **Instagram-only**. X (Twitter) capture is planned for **Phase 2C**.
8. **Optional local ML packages:** `sentence-transformers` requires PyTorch and initial weight download; when offline or absent, embeddings automatically fall back to deterministic local feature-hashing (`EMBEDDING_BACKEND=hash`). Ollama fallback is disabled by default (`OLLAMA_FALLBACK_ENABLED=false`).
9. **Software license not yet chosen:** Repository license selection remains pending owner approval.
