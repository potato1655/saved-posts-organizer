"""Phase 1 regression tests: media SSRF/path/size/signature checks, API auth/CORS, Gemini key redaction, XSS links, and LOCAL_ONLY_MODE."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import REPO_ROOT, Settings
from app.db import Database
from app.main import create_app
from app.models import PostCaptureRequest
from app.pipeline.audio import analyze_post_audio
from app.pipeline.embeddings import compute_embedding
from app.pipeline.factcheck import run_fact_check_pass
from app.pipeline.media import (
    MediaSecurityError,
    PinnedPublicIPBackend,
    cache_media_items,
    download_media_safely,
    prepare_post_media,
    validate_media_url,
)
from app.pipeline.runner import run_post_analysis
from app.providers.base import ProviderUnavailableError
from app.providers.gemini import GeminiProvider
from app.providers.ollama import OllamaProvider, validate_local_ollama_url
from app.providers.router import ProviderRouter
from app.queue import process_one_job


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(10, 120, 200)).save(buf, format="JPEG")
    return buf.getvalue()


# --- C2: Media downloader security ---


def test_api_capture_rejects_local_paths_and_traversal(client):
    bad_inputs = [
        r"C:\Windows\win.ini",
        r"C:\Users\Shivansh\.env",
        "../../.env",
        "/etc/passwd",
        "file:///C:/Windows/win.ini",
        "javascript:alert(1)",
    ]
    for bad in bad_inputs:
        resp = client.post(
            "/posts/capture",
            json={
                "url": "https://www.instagram.com/p/SEC1/",
                "media_urls": [bad],
            },
        )
        assert resp.status_code == 422, f"Expected 422 for {bad}, got {resp.status_code}"


def test_cache_media_items_blocks_untrusted_local_paths_and_traversal(tmp_path: Path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")
    fixtures_dir = tmp_path / "fixtures"
    fixtures_dir.mkdir()
    allowed_img = fixtures_dir / "ok.jpg"
    allowed_img.write_bytes(_make_jpeg_bytes())

    traversal = str(fixtures_dir / ".." / "secret.txt")
    res = cache_media_items(
        "post1",
        [str(secret), traversal, r"C:\Windows\win.ini", str(allowed_img)],
        tmp_path / "cache",
        trusted_local_roots=[fixtures_dir],
    )
    assert len(res) == 1
    assert res[0][0].name == "item_3.jpg"


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1/image.jpg",
        "http://localhost/image.jpg",
        "http://[::1]/image.jpg",
        "http://10.0.0.5/image.jpg",
        "http://172.16.0.10/image.jpg",
        "http://192.168.1.50/image.jpg",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
    ],
)
def test_validate_media_url_blocks_loopback_private_link_local(bad_url: str):
    with pytest.raises(MediaSecurityError):
        validate_media_url(bad_url)


def test_validate_media_url_blocks_dns_rebinding_to_private_ip():
    with pytest.raises(MediaSecurityError):
        validate_media_url(
            "https://scontent.cdninstagram.com/photo.jpg",
            resolve_dns=lambda _h, _p: ["10.1.2.3"],
        )


def test_validate_media_url_enforces_instagram_cdn_suffix_allowlist():
    for allowed in (
        "https://scontent-iad3-1.cdninstagram.com/v/t51/pic.jpg",
        "https://video.xx.fbcdn.net/v/t42/clip.mp4",
        "https://www.instagram.com/media/pic.jpg",
    ):
        normalized, ips = validate_media_url(allowed, resolve_dns=lambda _h, _p: ["93.184.216.34"])
        assert normalized == allowed
        assert ips == ["93.184.216.34"]

    for blocked in (
        "https://evil.example.com/pic.jpg",
        "https://evilcdninstagram.com/pic.jpg",
        "https://cdninstagram.com.attacker.tld/pic.jpg",
        "https://93.184.216.34/pic.jpg",
    ):
        with pytest.raises(MediaSecurityError):
            validate_media_url(blocked, resolve_dns=lambda _h, _p: ["93.184.216.34"])


def test_pinned_public_ip_backend_blocks_rebinding_and_pins_ip(monkeypatch):
    # First call (validate_media_url) sees public IP, second call (connect_tcp) simulates DNS rebinding to 127.0.0.1
    call_count = {"n": 0}

    def rebinding_dns(_h: str, _p: int) -> list[str]:
        call_count["n"] += 1
        return ["93.184.216.34"] if call_count["n"] == 1 else ["127.0.0.1"]

    backend = PinnedPublicIPBackend(resolve_dns=rebinding_dns)
    # Initial validation succeeds
    validate_media_url("https://scontent.cdninstagram.com/pic.jpg", resolve_dns=rebinding_dns)
    # Connection-time resolution catches rebinding to 127.0.0.1 before opening socket
    with pytest.raises(MediaSecurityError, match="non-public IP"):
        backend.connect_tcp("scontent.cdninstagram.com", 443)

    # Verify when public IP is returned, connect_tcp connects directly to the pinned IP (not hostname)
    connect_targets: list[str] = []

    def fake_super_connect(self, host, port, timeout=None, local_address=None, socket_options=None):
        connect_targets.append(host)
        return "FAKE_STREAM"

    import httpcore

    monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", fake_super_connect)
    pin_backend = PinnedPublicIPBackend(resolve_dns=lambda _h, _p: ["93.184.216.34"])
    stream = pin_backend.connect_tcp("scontent.cdninstagram.com", 443)
    assert stream == "FAKE_STREAM"
    assert connect_targets == ["93.184.216.34"]
    assert pin_backend.connected_ips == ["93.184.216.34"]


def test_download_media_blocks_redirect_to_private_ip_and_disallowed_host():
    def handler_private(request: httpx.Request) -> httpx.Response:
        if request.url.host == "scontent.cdninstagram.com":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:8765/health"})
        raise AssertionError("Should not follow redirect to 127.0.0.1")

    client = httpx.Client(transport=httpx.MockTransport(handler_private), follow_redirects=False)
    with pytest.raises(MediaSecurityError):
        download_media_safely(
            "https://scontent.cdninstagram.com/pic.jpg",
            resolve_dns=lambda host, _p: ["93.184.216.34"] if "cdninstagram" in host else ["127.0.0.1"],
            client=client,
        )

    def handler_external(request: httpx.Request) -> httpx.Response:
        if request.url.host == "scontent.cdninstagram.com":
            return httpx.Response(302, headers={"Location": "https://attacker.example.com/pic.jpg"})
        raise AssertionError("Should not follow redirect to unapproved host")

    client_ext = httpx.Client(transport=httpx.MockTransport(handler_external), follow_redirects=False)
    with pytest.raises(MediaSecurityError, match="allowed CDN suffixes"):
        download_media_safely(
            "https://scontent.cdninstagram.com/pic.jpg",
            resolve_dns=lambda _h, _p: ["93.184.216.34"],
            client=client_ext,
        )


def test_download_media_allows_safe_redirect_and_checks_signature():
    jpeg = _make_jpeg_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "scontent.cdninstagram.com":
            return httpx.Response(302, headers={"Location": "https://video.xx.fbcdn.net/final.jpg"})
        return httpx.Response(200, headers={"Content-Type": "image/jpeg"}, content=jpeg)

    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    data, kind, ext = download_media_safely(
        "https://scontent.cdninstagram.com/pic.jpg",
        resolve_dns=lambda _h, _p: ["93.184.216.34"],
        client=client,
    )
    assert kind == "image"
    assert ext == ".jpg"
    assert data == jpeg


def test_download_media_blocks_oversized_and_disguised_html():
    def oversized_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "image/jpeg"}, content=b"\xff\xd8\xff" + b"a" * 500)

    client_big = httpx.Client(transport=httpx.MockTransport(oversized_handler))
    with pytest.raises(MediaSecurityError, match="exceeded max size"):
        download_media_safely(
            "https://scontent.cdninstagram.com/big.jpg",
            max_bytes=100,
            resolve_dns=lambda _h, _p: ["93.184.216.34"],
            client=client_big,
        )

    def html_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "image/jpeg"}, content=b"<html><body>Login</body></html>")

    client_html = httpx.Client(transport=httpx.MockTransport(html_handler))
    with pytest.raises(MediaSecurityError, match="signature"):
        download_media_safely(
            "https://scontent.cdninstagram.com/login.jpg",
            resolve_dns=lambda _h, _p: ["93.184.216.34"],
            client=client_html,
        )


# --- C3: Local API authentication & CORS ---


def test_sensitive_endpoints_require_api_token_and_reject_bad_origins(tmp_path: Path):
    settings = Settings(
        db_path=str(tmp_path / "auth.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        enable_background_worker=False,
    )
    app = create_app(settings)
    # Token should be auto-generated into .api_token file
    token_file = tmp_path / ".api_token"
    assert token_file.exists()
    generated_token = token_file.read_text(encoding="utf-8").strip()
    assert len(generated_token) >= 20

    with TestClient(app) as unauth_client:
        # Health remains accessible and does not leak token
        health = unauth_client.get("/health")
        assert health.status_code == 200
        assert generated_token not in health.text
        assert health.json()["auth_required"] is True

        # Sensitive routes reject unauthenticated & wrong-token requests
        for method, path, body in (
            ("GET", "/posts", None),
            ("POST", "/posts/capture", {"url": "https://www.instagram.com/p/UNAUTH/"}),
            ("PATCH", "/posts/fake-id", {"user_note": "hacked"}),
            ("POST", "/posts/fake-id/confirm-move", {"collection_name": "X", "confirmed_by_user": True}),
            ("GET", "/collections", None),
            ("GET", "/stats", None),
            ("GET", "/debug/post/fake-id", None),
            ("POST", "/debug/replay/fake-id", None),
        ):
            r1 = unauth_client.request(method, path, json=body)
            assert r1.status_code == 401, f"{method} {path} should require auth"
            r2 = unauth_client.request(method, path, json=body, headers={"Authorization": "Bearer wrong-token"})
            assert r2.status_code == 401

        # Evil web origin is not allowed by CORS
        preflight_evil = unauth_client.options(
            "/posts",
            headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
        )
        assert "access-control-allow-origin" not in preflight_evil.headers

        # Extension origin is allowed by CORS
        ext_origin = "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        preflight_ext = unauth_client.options(
            "/posts",
            headers={"Origin": ext_origin, "Access-Control-Request-Method": "GET"},
        )
        assert preflight_ext.headers.get("access-control-allow-origin") == ext_origin

    # Authorized client works
    with TestClient(app, headers={"Authorization": f"Bearer {generated_token}"}) as auth_client:
        assert auth_client.get("/posts").status_code == 200


# --- H1: Gemini API key header & error sanitization ---


def test_gemini_uses_header_and_sanitizes_errors_in_db_and_debug(tmp_path: Path):
    secret_key = "AIzaSyTestSecretKeyValue1234567890"
    seen_urls: list[str] = []
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_headers.append(dict(request.headers))
        raise httpx.ConnectError(f"Failed connecting to https://generativelanguage.googleapis.com/v1beta?key={secret_key}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    gemini = GeminiProvider(api_key=secret_key, client=client)

    with pytest.raises(ProviderUnavailableError) as exc_info:
        gemini.generate("Hello")

    assert secret_key not in str(exc_info.value)
    assert "?key=" not in seen_urls[0]
    assert seen_headers[0].get("x-goog-api-key") == secret_key

    # Verify queue failure stores sanitized error without leaking secret_key in DB or /debug/post/{id}
    settings = Settings(
        db_path=str(tmp_path / "g.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        gemini_api_key=secret_key,
        api_token="tok-123456",
        llm_provider="gemini",
        enable_background_worker=False,
    )
    app = create_app(settings)
    db = app.state.db
    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/GERR1/", caption="Test"))
    db.enqueue_job(post["id"], max_attempts=1)

    router = ProviderRouter(settings=settings, db=db, gemini=gemini)
    process_one_job(db, settings, router)

    with TestClient(app, headers={"Authorization": "Bearer tok-123456"}) as api_client:
        dbg = api_client.get(f"/debug/post/{post['id']}")
        assert dbg.status_code == 200
        assert secret_key not in dbg.text
        assert "[REDACTED]" in dbg.json()["post"]["last_error"]


# --- H3: Fact-check link sanitization in extension ---


def test_extension_factcheck_link_sanitization_via_node():
    script = r"""
    const assert = require('assert');
    const { safeHttpUrl, renderFactCheckSourceHtml } = require('./extension/content/url_utils.js');
    const escapeHtml = (s) => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');

    assert.strictEqual(safeHttpUrl('https://example.org/report?a=1'), 'https://example.org/report?a=1');
    assert.strictEqual(safeHttpUrl('http://example.org/test'), 'http://example.org/test');
    assert.strictEqual(safeHttpUrl('javascript:alert(1)'), null);
    assert.strictEqual(safeHttpUrl('data:text/html,<script>alert(1)</script>'), null);
    assert.strictEqual(safeHttpUrl('not a url'), null);

    const safeHtml = renderFactCheckSourceHtml({ title: 'Report', url: 'https://example.org/report' }, escapeHtml);
    assert.ok(safeHtml.includes('href="https://example.org/report"'));
    assert.ok(safeHtml.includes('rel="noopener noreferrer"'));

    for (const bad of ['javascript:alert(1)', 'data:text/html,xss', 'ht!tp://bad']) {
      const out = renderFactCheckSourceHtml({ title: 'Bad', url: bad }, escapeHtml);
      assert.ok(!out.includes('<a '), 'Should not render anchor for ' + bad);
      assert.ok(!out.includes('href='), 'Should not include href for ' + bad);
      assert.ok(out.startsWith('<span '), 'Should render plain span for ' + bad);
    }
    console.log('URL_SANITIZATION_OK');
    """
    proc = subprocess.run(
        ["node", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "URL_SANITIZATION_OK" in proc.stdout


# --- M6 & Debug default: LOCAL_ONLY_MODE & DEBUG_MODE=false ---


def test_default_debug_mode_is_false_and_env_example_matches():
    s = Settings(_env_file=None)
    assert s.debug_mode is False
    assert s.local_only_mode is False

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "DEBUG_MODE=false" in env_example
    assert "LOCAL_ONLY_MODE=false" in env_example


def test_local_only_mode_blocks_cloud_llm_web_search_remote_media_and_hf_downloads(tmp_path: Path, monkeypatch):
    db = Database(tmp_path / "local.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "local.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        gemini_api_key="AIzaSyFakeKey1234567890",
        llm_provider="auto",
        local_only_mode=True,
    )

    # 1. Router skips Gemini even when key is present; uses Ollama only
    gemini_called = {"called": False}

    class ForbiddenGemini(GeminiProvider):
        def generate(self, *args, **kwargs):
            gemini_called["called"] = True
            raise AssertionError("Gemini must never be called in LOCAL_ONLY_MODE")

    def ollama_ok(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": '{"summary":"local only"}'}, "eval_count": 10})

    router = ProviderRouter(
        settings=settings,
        db=db,
        gemini=ForbiddenGemini(api_key=settings.gemini_api_key),
        ollama=OllamaProvider(client=httpx.Client(transport=httpx.MockTransport(ollama_ok))),
    )
    resp = router.generate("Test", expect_json=True)
    assert gemini_called["called"] is False
    assert resp.provider == "ollama"

    # Explicit gemini mode is blocked
    settings_gemini = settings.model_copy(update={"llm_provider": "gemini"})
    router_g = ProviderRouter(settings=settings_gemini, db=db)
    with pytest.raises(ProviderUnavailableError, match="LOCAL_ONLY_MODE"):
        router_g.generate("Test")

    # 2. Fact-check skips external web search
    fc_res, fc_status = run_fact_check_pass(
        router,
        {"id": "p1"},
        ["City transit ridership rose 40 percent in 2025."],
        local_only_mode=True,
    )
    assert fc_res == []
    assert fc_status == "skipped_local_only"

    # 3. Remote media downloads are skipped
    cached = cache_media_items(
        "p1",
        ["https://cdn.example.com/photo.jpg"],
        tmp_path / "media",
        local_only_mode=True,
    )
    assert cached == []

    # 4. SentenceTransformer and WhisperModel receive local_files_only=True
    st_calls: list[dict] = []

    class FakeST:
        def __init__(self, model_name, **kwargs):
            st_calls.append({"model": model_name, **kwargs})

        def encode(self, _text, **_kwargs):
            return [0.1, 0.2]

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeST))
    vec = compute_embedding(
        "hello world",
        settings.model_copy(
            update={"embedding_backend": "sentence_transformers", "embedding_model": "test-local-st-model"}
        ),
    )
    assert vec == [0.1, 0.2]
    assert st_calls[0]["local_files_only"] is True

    whisper_calls: list[dict] = []

    class FakeWhisper:
        def __init__(self, size, **kwargs):
            whisper_calls.append({"size": size, **kwargs})

        def transcribe(self, _path, **_kwargs):
            return [SimpleNamespace(text="hello")], None

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisper))
    wav = tmp_path / "speech.wav"
    import math, wave, numpy as np

    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    env = np.where((np.sin(2 * math.pi * 2.5 * t) > 0.1), 0.7, 0.02)
    sig = env * (0.6 * np.sin(2 * math.pi * 650 * t) + 0.4 * np.sin(2 * math.pi * 1300 * t))
    pcm = (np.clip(sig, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    audio_res = analyze_post_audio(
        {"id": "p1", "raw_captured": {}},
        wav,
        whisper_model="tiny-test-local-only",
        local_only_mode=True,
    )
    assert audio_res.transcript == "hello"
    assert whisper_calls[0]["local_files_only"] is True


# --- Phase 1.1: Loopback-only Ollama & cached media reuse in LOCAL_ONLY_MODE ---


@pytest.mark.parametrize(
    "remote_url",
    [
        "http://192.168.1.50:11434",
        "http://10.0.0.12:11434",
        "http://8.8.8.8:11434",
        "https://ollama.remote.example.com",
        "http://user:pass@127.0.0.1:11434",
        "file:///127.0.0.1/ollama",
    ],
)
def test_local_only_mode_rejects_remote_ollama_urls(tmp_path: Path, remote_url: str):
    with pytest.raises(ProviderUnavailableError):
        validate_local_ollama_url(remote_url)

    db = Database(tmp_path / "ol_sec.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "ol_sec.db"),
        llm_provider="ollama",
        ollama_base_url=remote_url,
        local_only_mode=True,
    )
    called = {"http": False}

    def fail_if_called(_req: httpx.Request) -> httpx.Response:
        called["http"] = True
        raise AssertionError("Remote Ollama URL must never be contacted in LOCAL_ONLY_MODE")

    ollama = OllamaProvider(
        base_url=remote_url,
        local_only_mode=True,
        client=httpx.Client(transport=httpx.MockTransport(fail_if_called)),
    )
    router = ProviderRouter(settings=settings, db=db, ollama=ollama)
    with pytest.raises(ProviderUnavailableError):
        router.generate("Hello")
    assert called["http"] is False


def test_local_only_mode_allows_loopback_ollama_and_blocks_localhost_hijack():
    assert validate_local_ollama_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert validate_local_ollama_url("http://[::1]:11434") == "http://[::1]:11434"
    assert validate_local_ollama_url("http://localhost:11434", resolve_dns=lambda _h, _p: ["127.0.0.1"]) == "http://localhost:11434"
    with pytest.raises(ProviderUnavailableError):
        validate_local_ollama_url("http://localhost:11434", resolve_dns=lambda _h, _p: ["203.0.113.5"])


def test_local_only_mode_reuses_cached_image_and_video_without_network(tmp_path: Path, monkeypatch):
    import av

    def forbid_network(*_args, **_kwargs):
        raise AssertionError("LOCAL_ONLY_MODE must make zero outbound media requests")

    monkeypatch.setattr("app.pipeline.media.download_media_safely", forbid_network)

    db = Database(tmp_path / "cached.db")
    db.init_schema()
    cache_dir = tmp_path / "media_cache"
    settings = Settings(
        db_path=str(tmp_path / "cached.db"),
        media_cache_dir=str(cache_dir),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        local_only_mode=True,
    )
    router = ProviderRouter(settings=settings, db=db)

    # 1. Existing cached image analyzed offline
    p_img, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/CACHED_IMG/",
            caption="Sourdough bread crumb check",
            media_urls=[{"url": "https://scontent.cdninstagram.com/v/img.jpg", "kind": "image", "index": 0}],
            media_type="image",
        )
    )
    img_cache_dir = cache_dir / p_img["id"]
    img_cache_dir.mkdir(parents=True, exist_ok=True)
    cached_jpg = img_cache_dir / "item_0.jpg"
    cached_jpg.write_bytes(_make_jpeg_bytes())

    analyzed_img = run_post_analysis(db, settings, router, p_img["id"], ocr_fn=lambda _p: "CRUMB 75%")
    assert analyzed_img["media_paths"] == [str(cached_jpg)]
    assert len(analyzed_img["visual_descriptions"]) >= 1
    assert analyzed_img["ocr_text"] == "CRUMB 75%"
    assert analyzed_img["unavailable_layers"] == []

    # 2. Existing cached video processed offline
    p_vid, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/reel/CACHED_VID/",
            caption="Quick cooking clip",
            media_urls=[{"url": "https://video.xx.fbcdn.net/v/reel.mp4", "kind": "video", "index": 0}],
            media_type="reel",
        )
    )
    vid_cache_dir = cache_dir / p_vid["id"]
    vid_cache_dir.mkdir(parents=True, exist_ok=True)
    cached_mp4 = vid_cache_dir / "item_0.mp4"
    with av.open(str(cached_mp4), mode="w") as container:
        vstream = container.add_stream("mpeg4", rate=5)
        vstream.width = 64
        vstream.height = 64
        vstream.pix_fmt = "yuv420p"
        for i in range(5):
            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64), color=(i * 40, 100, 150)))
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)

    analyzed_vid = run_post_analysis(db, settings, router, p_vid["id"], ocr_fn=lambda _p: "")
    assert analyzed_vid["media_paths"] == [str(cached_mp4)]
    assert len(analyzed_vid["visual_descriptions"]) >= 1
    assert analyzed_vid["unavailable_layers"] == []


def test_local_only_mode_missing_and_invalid_cache_records_unavailable_layers(tmp_path: Path, monkeypatch):
    def forbid_network(*_args, **_kwargs):
        raise AssertionError("Missing cached media must never trigger HTTP requests in LOCAL_ONLY_MODE")

    monkeypatch.setattr("app.pipeline.media.download_media_safely", forbid_network)

    db = Database(tmp_path / "missing.db")
    db.init_schema()
    cache_dir = tmp_path / "media_cache"
    settings = Settings(
        db_path=str(tmp_path / "missing.db"),
        media_cache_dir=str(cache_dir),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        embedding_backend="hash",
        local_only_mode=True,
    )
    router = ProviderRouter(settings=settings, db=db)

    # 3. Missing cached media for Reel records specific unavailable layers and marks incomplete
    p_missing, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/reel/MISSING_MEDIA/",
            caption="Breaking transit ridership rose 40 percent in 2025.",
            media_urls=[{"url": "https://video.xx.fbcdn.net/v/missing.mp4", "kind": "video", "index": 0}],
            media_type="reel",
        )
    )
    analyzed_missing = run_post_analysis(db, settings, router, p_missing["id"])
    assert analyzed_missing["media_paths"] == []
    assert analyzed_missing["audio_classification"] == "unavailable"
    assert set(analyzed_missing["unavailable_layers"]) == {
        "visual_analysis",
        "ocr",
        "video_frames",
        "audio_classification",
        "audio_transcription",
    }
    assert "Incomplete analysis" in analyzed_missing["ai_summary"]
    assert "unavailable analysis layers" in analyzed_missing["extracted_text"].lower()

    # 4. Invalid cached file (HTML disguised as item_0.jpg) is rejected
    p_bad, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/INVALID_CACHE/",
            caption="Recipe card photo",
            media_urls=[{"url": "https://scontent.cdninstagram.com/v/bad.jpg", "kind": "image", "index": 0}],
            media_type="image",
        )
    )
    bad_dir = cache_dir / p_bad["id"]
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "item_0.jpg").write_text("<html>not an image</html>", encoding="utf-8")

    media_res = prepare_post_media(p_bad, cache_dir, local_only_mode=True)
    assert media_res.media_paths == []
    assert media_res.invalid_media_count == 1
    assert set(media_res.unavailable_layers) == {"visual_analysis", "ocr"}
