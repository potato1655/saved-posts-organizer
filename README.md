# saved-posts-organizer

A local-first Chrome extension (Manifest V3) and Python/FastAPI backend that analyzes your saved Instagram posts across every layer (caption, comments, OCR, video frames/carousels, audio classification & speech), suggests collections, fact-checks checkable claims, and lets you add personal notes and corrections.

> [!WARNING]
> **Gemini Free Tier Privacy Notice:** If you use the Google Gemini API free tier as your primary provider, Google's terms state that prompts, media, and outputs submitted on the free tier may be used for product improvement and model training. Avoid sending sensitive/private content through the free tier, or set `LLM_PROVIDER=ollama` in `.env` to run 100% locally.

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
- **Resilient queue & budget caps:** Persistent SQLite job queue with exponential backoff on `429`/quota errors, automatic fallback from Gemini to local Ollama, and configurable monthly request/token budget caps.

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
- `GEMINI_API_KEY`: Your Gemini API key (free tier). Leave blank or set `LLM_PROVIDER=ollama` to run locally.
- `LLM_PROVIDER`: `auto` (Gemini primary -> Ollama fallback), `gemini`, `ollama`, or `mock` (offline deterministic testing).
- `MONTHLY_REQUEST_BUDGET` / `MONTHLY_TOKEN_BUDGET`: Monthly API usage caps.
- `DAILY_MOVE_CAP`: Daily confirm-to-move limit (default `25`).
- `DEBUG_MODE=true`: Saves intermediate frames, OCR text, transcript, and raw LLM JSON under `backend/data/debug_output/{post_id}/`.

Run the local backend:

```powershell
cd backend
..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8765 --reload
```

Verify health:
- Open `http://127.0.0.1:8765/health` (or `http://127.0.0.1:8765/docs` for OpenAPI Swagger UI).

### 2. Load the Chrome Extension (Manifest V3)

1. Open Chrome and navigate to `chrome://extensions/`.
2. Enable **Developer mode** (toggle in the top-right corner).
3. Click **Load unpacked**.
4. Select the `extension/` folder inside this repository.
5. Pin **Saved Posts Organizer**, click its icon to verify `Backend: OK` and adjust your **Daily Move Cap** if desired.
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

See [TESTING.md](TESTING.md) for milestone-by-milestone verification instructions.

---

## Known Limitations

1. **Instagram DOM volatility:** Instagram frequently changes class names, modal structures, and obfuscated markup. All selectors are isolated in `extension/config/selectors.js`, so broken extraction or collection-picker UI clicks only require updating that file.
2. **Signed/expiring Instagram CDN media URLs:** Image and video URLs captured from Instagram pages often include temporary auth tokens (`oe=...`). If a job sits queued for many hours before running, media download may fail unless re-captured from the browser.
3. **Private / DRM / authenticated media fetches:** Direct HTTP downloads from Python do not carry your browser cookies; public CDN asset URLs generally work, while gated/authenticated endpoints may fail to download locally.
4. **Confirm-to-move UI assistance:** Instagram's collection picker dialog varies across desktop layouts (feed vs. Saved modal vs. Reel viewer). If the UI option cannot be clicked automatically after you press **Confirm Move**, the backend still records your confirmed `final_collection` and increments the daily cap counter, while prompting you to select it in Instagram's native picker if needed.
5. **Local embedding fallback vs. `sentence-transformers`:** `sentence-transformers` is listed in `backend/requirements.txt` for semantic embeddings (`BAAI/bge-small-en-v1.5`), and requires PyTorch + first-run model download (~130 MB). If `sentence-transformers` is not installed or offline, the backend automatically falls back to a deterministic 384-dim feature-hashing embedder (`EMBEDDING_BACKEND=hash`) so local similarity retrieval still works without errors.
6. **Live external integrations in CI:** Automated tests verify Gemini, Ollama, Whisper, and DuckDuckGo behavior using `httpx.MockTransport` and injected stubs; live Gemini API, live Ollama server, and live `instagram.com` DOM interactions require your own keys/local Ollama/browser session.
