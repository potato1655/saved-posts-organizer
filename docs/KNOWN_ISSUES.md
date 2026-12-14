# Known Issues & Backlog

This document tracks verified remaining limitations and pending engineering work, separated by whether an item is an active limitation or scheduled for an upcoming phase.

## Current Limitations (Phase 2A / 2B.0)

1. **Instagram DOM volatility:** Selectors are isolated in `extension/config/selectors.js`, so layout updates on `instagram.com` require updating that configuration file and reloading the extension.
2. **Signed/expiring Instagram CDN URLs & `blob:` Reel video streams:** Direct HTTP downloads from the local backend do not carry browser cookies, and Instagram `<video>` elements often expose browser-scoped `blob:` MediaSource URLs. Unsupported URLs are filtered at capture time (`raw_captured.unsupported_media`); thumbnail-only Reels are flagged honestly (`thumbnail_only`, `video_frames`, `audio_classification`, `audio_transcription` marked unavailable) instead of claiming full video analysis.
3. **Interactive Chrome browser verification pending:** Automated backend/API/Node DOM tests cover the dashboard (`http://127.0.0.1:8765/dashboard`), cookie/CSRF session handoff, and extension scripts; live visual verification in an interactive Chrome session on `instagram.com` remains a manual check until verified interactively.
4. **Sequential non-incremental reanalysis (resolved in Phase 2B.1):** Re-analyzing a post currently re-runs stages rather than reusing unchanged intermediate checkpoints (`ocr`, `transcript`, `visual_descriptions`).
5. **Single active Gemini model & reactive backoff (resolved in Phase 2B.2):** `LLM_PROVIDER=gemini` currently dispatches against `GEMINI_MODEL` and defers on HTTP `429` rather than rotating across a capability-aware free-tier Gemini model pool with proactive RPM/TPM/RPD headroom reservations.
6. **Confirm-to-move UI assistance:** Instagram's native collection picker dialog varies across desktop layouts; if automatic UI clicking fails after user confirmation, the backend still records `final_collection` and increments `daily_move_cap` while notifying the user. *(Move confirmation/outcome separation hardening remains in backlog.)*
7. **Platform support:** Capture is currently **Instagram-only**. X (Twitter) capture is planned for **Phase 2C**.
8. **Optional local ML packages:** `sentence-transformers` requires PyTorch and initial weight download; when offline or absent, embeddings automatically fall back to deterministic local feature-hashing (`EMBEDDING_BACKEND=hash`). Ollama fallback is disabled by default (`OLLAMA_FALLBACK_ENABLED=false`).
9. **Software license not yet chosen:** Repository license selection remains pending owner approval.
