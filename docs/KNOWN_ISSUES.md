# Known Issues & Backlog

This document tracks verified remaining limitations and pending engineering work, separated by whether an item is an active limitation or scheduled for an upcoming phase.

## Current Limitations (Phase 2A / 2B.0)

1. **Instagram DOM volatility:** Selectors are isolated in `extension/config/selectors.js`, so layout updates on `instagram.com` require updating that configuration file and reloading the extension.
2. **Incomplete Instagram Saved grid, carousel & `blob:` Reel captures:**
   - `/saved/` grid tiles only contain tile thumbnails (`img.src`) and `img.alt`, omitting full captions, authors, comments, carousel slides 2..N, and video streams.
   - Carousel slides 2..N and lazy-loaded media are not walked automatically yet; desktop `/reels/` views often lack `<article>` wrappers (`overlay.js` falls back to bare URL metadata on Save clicks).
   - Instagram `<video>` elements frequently expose browser-scoped `blob:` MediaSource URLs (`extractor.js` filters unsupported URLs into `unsupported_media`); backend direct HTTP downloads cannot fetch `blob:` streams, so thumbnail-only Reels are marked `thumbnail_only`, `video_frames`, `audio_classification`, `audio_transcription` unavailable rather than claiming complete Reel analysis. Controlled dedicated-tab capture recovery is investigated in Phase 2B.0.1 and planned post-2B.1.
3. **Browser verification scope:** Headless Chromium/Edge (`--load-extension`) + CDP and the interactive `browser` subagent verified **Open Dashboard** popup authentication (missing/invalid/offline errors, single-use bootstrap -> `HttpOnly` cookie, `F5` refresh, logout) and all 4 dashboard views end-to-end. Live `instagram.com` DOM extraction and manual toolbar clicking in branded Chrome remain verified only via user session testing (`chrome://extensions/` enforces interactive loading in Chrome 159+).
4. **Sequential non-incremental reanalysis (resolved in Phase 2B.1):** Re-analyzing a post currently re-runs stages rather than reusing unchanged intermediate checkpoints (`ocr`, `transcript`, `visual_descriptions`).
5. **Single active Gemini model & reactive backoff (resolved in Phase 2B.2):** `LLM_PROVIDER=gemini` currently dispatches against `GEMINI_MODEL` and defers on HTTP `429` rather than rotating across a capability-aware free-tier Gemini model pool with proactive RPM/TPM/RPD headroom reservations.
6. **Confirm-to-move UI assistance:** Instagram's native collection picker dialog varies across desktop layouts; if automatic UI clicking fails after user confirmation, the backend still records `final_collection` and increments `daily_move_cap` while notifying the user. *(Move confirmation/outcome separation hardening remains in backlog.)*
7. **Platform support:** Capture is currently **Instagram-only**. X (Twitter) capture is planned for **Phase 2C**.
8. **Optional local ML packages:** `sentence-transformers` requires PyTorch and initial weight download; when offline or absent, embeddings automatically fall back to deterministic local feature-hashing (`EMBEDDING_BACKEND=hash`). Ollama fallback is disabled by default (`OLLAMA_FALLBACK_ENABLED=false`).
9. **Software license not yet chosen:** Repository license selection remains pending owner approval.
