"""Media caching, SSRF/IP-pinning/signature validation, carousel slides, video frame sampling, and audio extraction."""

from __future__ import annotations

import io
import ipaddress
import math
import re
import shutil
import socket
import ssl
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import urljoin, urlsplit

import httpcore
import httpx
import numpy as np
from PIL import Image

from app.logging_setup import get_stage_logger

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
ALLOWED_SCHEMES = {"http", "https"}
BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}
DEFAULT_MEDIA_HOST_SUFFIXES = ("cdninstagram.com", "fbcdn.net", "instagram.com")
CACHED_ITEM_RE = re.compile(r"^item_(\d+)\.[a-z0-9]+$", re.IGNORECASE)


class MediaSecurityError(ValueError):
    """Raised when a media URL, local path, redirect, size, or file signature fails security checks."""


@dataclass
class MediaExtractionResult:
    media_paths: list[Path] = field(default_factory=list)
    image_paths: list[Path] = field(default_factory=list)  # images + carousel slides + sampled video frames
    video_paths: list[Path] = field(default_factory=list)
    audio_path: Path | None = None
    video_duration_seconds: float = 0.0
    frame_timestamps: list[float] = field(default_factory=list)
    unavailable_layers: list[str] = field(default_factory=list)
    missing_media_count: int = 0
    invalid_media_count: int = 0


def compute_frame_sample_count(duration_seconds: float, min_frames: int = 3, max_frames: int = 10) -> int:
    """Samples more frames for longer videos/Reels, clamped to [min_frames, max_frames]."""
    if duration_seconds <= 0:
        return min_frames
    estimated = int(math.ceil(duration_seconds / 5.0))
    return max(min_frames, min(max_frames, estimated))


def is_public_ip(ip_str: str) -> bool:
    """Returns True only for globally routable public IPv4/IPv6 addresses."""
    try:
        ip_obj = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return False

    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped:
        ip_obj = ip_obj.ipv4_mapped

    return bool(
        ip_obj.is_global
        and not (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        )
    )


def is_allowed_media_host(hostname: str, allowed_host_suffixes: Sequence[str]) -> bool:
    """Matches hostname against configured domain suffixes on exact DNS label boundaries (fails closed)."""
    if not allowed_host_suffixes:
        return False
    host = hostname.strip().lower().rstrip(".")
    if not host:
        return False
    for raw_suffix in allowed_host_suffixes:
        suffix = raw_suffix.strip().lower().lstrip(".").rstrip(".")
        if not suffix:
            continue
        if host == suffix or host.endswith(f".{suffix}"):
            return True
    return False


def default_dns_resolver(hostname: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    return list({info[4][0] for info in infos if info and len(info) >= 5 and info[4]})


def validate_media_url(
    url: str,
    *,
    allowed_host_suffixes: Sequence[str] | None = DEFAULT_MEDIA_HOST_SUFFIXES,
    resolve_dns: Callable[[str, int], list[str]] | None = None,
) -> tuple[str, list[str]]:
    """
    Validates scheme, hostname allowlist, and DNS-resolved public IP addresses.
    Returns (normalized_url, validated_public_ips).
    """
    raw = (url or "").strip()
    if not raw:
        raise MediaSecurityError("Empty media URL")

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise MediaSecurityError(f"Unsupported or unsafe URL scheme: {scheme or 'none'}")

    if parts.username or parts.password:
        raise MediaSecurityError("Credentials in media URL are not allowed")

    hostname = (parts.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise MediaSecurityError("Missing hostname in media URL")

    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(".local") or hostname.endswith(".internal"):
        raise MediaSecurityError(f"Blocked internal hostname: {hostname}")

    port = parts.port or (443 if scheme == "https" else 80)

    if allowed_host_suffixes is None or not any(s.strip() for s in allowed_host_suffixes):
        raise MediaSecurityError("Media host allowlist is empty; refusing download (fail-closed).")

    # Reject literal IPs (even public ones) when CDN hostname allowlist is enforced
    is_ip_literal = False
    try:
        ipaddress.ip_address(hostname.split("%", 1)[0])
        is_ip_literal = True
    except ValueError:
        pass

    if is_ip_literal:
        if not is_public_ip(hostname):
            raise MediaSecurityError(f"Blocked non-public IP address: {hostname}")
        raise MediaSecurityError(f"IP literal media host '{hostname}' is not in allowed CDN suffixes")

    if not is_allowed_media_host(hostname, allowed_host_suffixes):
        raise MediaSecurityError(f"Media host '{hostname}' is outside allowed CDN suffixes")

    resolver = resolve_dns or default_dns_resolver
    try:
        ips = resolver(hostname, port)
    except OSError as exc:
        raise MediaSecurityError(f"DNS resolution failed for {hostname}: {exc}") from exc

    if not ips:
        raise MediaSecurityError(f"DNS resolution returned no addresses for {hostname}")

    for ip in ips:
        if not is_public_ip(ip):
            raise MediaSecurityError(f"Hostname {hostname} resolved to blocked non-public IP: {ip}")

    return raw, ips


class PinnedPublicIPBackend(httpcore.SyncBackend):
    """
    httpcore network backend that pins TCP connections directly to DNS-validated public IPs
    to prevent DNS rebinding TOCTOU while preserving TLS SNI/certificate verification
    and the original HTTP Host header.
    """

    def __init__(self, resolve_dns: Callable[[str, int], list[str]] | None = None) -> None:
        self._resolve_dns = resolve_dns or default_dns_resolver
        self.connected_ips: list[str] = []

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.NetworkStream:
        host_str = host.decode("ascii") if isinstance(host, bytes) else str(host)
        clean_host = host_str.strip().lower().rstrip(".")

        try:
            ipaddress.ip_address(clean_host.split("%", 1)[0])
            ips = [clean_host]
        except ValueError:
            try:
                ips = self._resolve_dns(clean_host, port)
            except OSError as exc:
                raise MediaSecurityError(f"DNS resolution failed for {clean_host}: {exc}") from exc

        if not ips:
            raise MediaSecurityError(f"DNS resolution returned no addresses for {clean_host}")

        for ip in ips:
            if not is_public_ip(ip):
                raise MediaSecurityError(f"Blocked non-public IP '{ip}' during TCP connect for '{clean_host}'")

        last_exc: Exception | None = None
        for pinned_ip in ips:
            try:
                self.connected_ips.append(pinned_ip)
                return super().connect_tcp(
                    pinned_ip,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except Exception as exc:
                last_exc = exc

        raise last_exc or MediaSecurityError(f"Failed TCP connection to validated IPs for {clean_host}")


class _PoolResponseStream(httpx.SyncByteStream):
    """Adapts an httpcore response stream to httpx.SyncByteStream."""

    def __init__(self, core_response: httpcore.Response) -> None:
        self._core_response = core_response

    def __iter__(self) -> Iterator[bytes]:
        assert isinstance(self._core_response.stream, Iterator) or hasattr(self._core_response.stream, "__iter__")
        for chunk in self._core_response.stream:
            yield chunk

    def close(self) -> None:
        self._core_response.close()


class PinnedHTTPTransport(httpx.BaseTransport):
    """
    Supported httpx.BaseTransport wrapping httpcore.ConnectionPool with a public
    network_backend parameter (PinnedPublicIPBackend), TLS verification enabled,
    and env proxies disabled.
    """

    def __init__(
        self,
        *,
        resolve_dns: Callable[[str, int], list[str]] | None = None,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self.backend = PinnedPublicIPBackend(resolve_dns=resolve_dns)
        ctx = ssl_context or ssl.create_default_context()
        self._pool = httpcore.ConnectionPool(
            ssl_context=ctx,
            network_backend=self.backend,
            retries=0,
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        core_req = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=request.url.raw_scheme,
                host=request.url.raw_host,
                port=request.url.port,
                target=request.url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.stream,
            extensions=request.extensions,
        )
        core_resp = self._pool.handle_request(core_req)
        return httpx.Response(
            status_code=core_resp.status,
            headers=core_resp.headers,
            stream=_PoolResponseStream(core_resp),
            extensions=core_resp.extensions,
        )

    def close(self) -> None:
        self._pool.close()


def build_pinned_http_client(
    *,
    timeout_seconds: float = 20.0,
    resolve_dns: Callable[[str, int], list[str]] | None = None,
    ssl_context: ssl.SSLContext | None = None,
) -> httpx.Client:
    """Constructs an httpx.Client using PinnedHTTPTransport with TLS verification and IP pinning."""
    transport = PinnedHTTPTransport(resolve_dns=resolve_dns, ssl_context=ssl_context)
    return httpx.Client(
        transport=transport,
        timeout=timeout_seconds,
        follow_redirects=False,
        trust_env=False,
    )


def detect_media_signature(data: bytes) -> tuple[str, str] | None:
    """Inspects file magic bytes and returns (kind, canonical_ext) or None if invalid."""
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "image", ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image", ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image", ".webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image", ".gif"
    if data[:2] == b"BM":
        return "image", ".bmp"
    if data[4:8] == b"ftyp":
        return "video", ".mp4"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "video", ".webm"
    if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return "video", ".avi"
    return None


def validate_downloaded_media(data: bytes, content_type: str, declared_kind: str = "unknown") -> tuple[str, str]:
    """Validates HTTP Content-Type and binary file signature (plus Pillow decode check for images)."""
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if not (ct.startswith("image/") or ct.startswith("video/")):
        raise MediaSecurityError(f"Rejected non-media Content-Type: {ct or 'missing'}")

    sig = detect_media_signature(data)
    if sig is None:
        raise MediaSecurityError("Unrecognized or unsafe media file signature")

    sig_kind, ext = sig
    if ct.startswith("image/") and sig_kind != "image":
        raise MediaSecurityError(f"Content-Type {ct} does not match binary signature ({sig_kind})")
    if ct.startswith("video/") and sig_kind != "video":
        raise MediaSecurityError(f"Content-Type {ct} does not match binary signature ({sig_kind})")

    if sig_kind == "image":
        try:
            with Image.open(io.BytesIO(data)) as img:
                img.verify()
        except Exception as exc:
            raise MediaSecurityError(f"Invalid or corrupted image payload: {exc}") from exc

    return sig_kind, ext


def validate_cached_media_file(path: Path, *, max_bytes: int = 50 * 1024 * 1024) -> tuple[str, str]:
    """Validates an already-cached local media file (no symlinks, size limit, magic bytes, image/video integrity)."""
    if path.is_symlink() or not path.is_file():
        raise MediaSecurityError(f"Invalid cached media path: {path.name}")

    size = path.stat().st_size
    if size <= 0 or size > max_bytes:
        raise MediaSecurityError(f"Cached media size out of bounds ({size} bytes): {path.name}")

    with path.open("rb") as fh:
        header = fh.read(32)

    sig = detect_media_signature(header)
    if sig is None:
        raise MediaSecurityError(f"Unrecognized cached media signature: {path.name}")

    sig_kind, ext = sig
    if sig_kind == "image":
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as exc:
            raise MediaSecurityError(f"Corrupted cached image {path.name}: {exc}") from exc
    elif sig_kind == "video":
        try:
            import av  # type: ignore

            with av.open(str(path)) as container:
                if not any(s.type in ("video", "audio") for s in container.streams):
                    raise MediaSecurityError(f"Cached video has no media streams: {path.name}")
        except ImportError:
            pass
        except MediaSecurityError:
            raise
        except Exception as exc:
            raise MediaSecurityError(f"Corrupted cached video {path.name}: {exc}") from exc

    return sig_kind, ext


def download_media_safely(
    url: str,
    *,
    timeout_seconds: float = 20.0,
    max_bytes: int = 50 * 1024 * 1024,
    max_redirects: int = 5,
    declared_kind: str = "unknown",
    allowed_host_suffixes: Sequence[str] | None = DEFAULT_MEDIA_HOST_SUFFIXES,
    resolve_dns: Callable[[str, int], list[str]] | None = None,
    client: httpx.Client | None = None,
) -> tuple[bytes, str, str]:
    """
    Streams media over HTTP(S) with:
    - hostname suffix allowlist + SSRF IP validation on initial URL and every redirect Location
    - connection-level IP pinning with TLS SNI verification when using internal transport
    - strict byte size limit
    - Content-Type + magic-byte signature validation
    """
    current_url, _ = validate_media_url(
        url,
        allowed_host_suffixes=allowed_host_suffixes,
        resolve_dns=resolve_dns,
    )

    def _run_with_client(http_client: httpx.Client) -> tuple[bytes, str, str]:
        nonlocal current_url
        for _hop in range(max_redirects + 1):
            validate_media_url(
                current_url,
                allowed_host_suffixes=allowed_host_suffixes,
                resolve_dns=resolve_dns,
            )
            with http_client.stream("GET", current_url) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        raise MediaSecurityError("Redirect response missing Location header")
                    current_url = urljoin(current_url, location)
                    continue

                resp.raise_for_status()
                cl_header = resp.headers.get("content-length")
                if cl_header:
                    try:
                        if int(cl_header) > max_bytes:
                            raise MediaSecurityError(f"Media Content-Length {cl_header} exceeds limit {max_bytes}")
                    except ValueError:
                        pass

                content_type = resp.headers.get("content-type", "")
                ct_base = content_type.split(";", 1)[0].strip().lower()
                if not (ct_base.startswith("image/") or ct_base.startswith("video/")):
                    raise MediaSecurityError(f"Rejected non-media Content-Type: {ct_base or 'missing'}")

                buf = bytearray()
                for chunk in resp.iter_bytes(chunk_size=65536):
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise MediaSecurityError(f"Downloaded media exceeded max size limit ({max_bytes} bytes)")

                data = bytes(buf)
                kind, ext = validate_downloaded_media(data, content_type, declared_kind=declared_kind)
                return data, kind, ext

        raise MediaSecurityError(f"Exceeded max redirects ({max_redirects})")

    if client is not None:
        return _run_with_client(client)

    with build_pinned_http_client(timeout_seconds=timeout_seconds, resolve_dns=resolve_dns) as own_client:
        return _run_with_client(own_client)


def compute_file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_child_in_dir(parent_dir: Path, candidate: Path) -> Path | None:
    try:
        resolved_parent = parent_dir.resolve()
        resolved_cand = candidate.resolve(strict=True)
        if not resolved_cand.is_file() or resolved_cand.is_symlink():
            return None
        if not resolved_cand.is_relative_to(resolved_parent):
            return None
        return resolved_cand
    except OSError:
        return None


def _is_trusted_local_file(raw_path: str, trusted_roots: Sequence[Path]) -> Path | None:
    if not trusted_roots or not raw_path:
        return None
    if "://" in raw_path:
        return None
    try:
        candidate = Path(raw_path).resolve(strict=True)
    except OSError:
        return None
    if not candidate.is_file() or candidate.is_symlink():
        return None
    for root in trusted_roots:
        try:
            resolved_root = Path(root).resolve()
            if candidate.is_relative_to(resolved_root):
                return candidate
        except OSError:
            continue
    return None


def _safe_post_cache_dir(cache_root: Path, post_id: str) -> Path:
    resolved_root = cache_root.resolve()
    safe_name = Path(post_id).name
    if not safe_name or safe_name != post_id or safe_name in (".", ".."):
        raise MediaSecurityError(f"Invalid post_id for cache directory: {post_id!r}")
    post_dir = (resolved_root / safe_name).resolve()
    if not post_dir.is_relative_to(resolved_root):
        raise MediaSecurityError(f"Post cache directory escapes cache root: {post_id!r}")
    return post_dir


def _find_cached_item_for_index(post_dir: Path, idx: int) -> Path | None:
    if not post_dir.exists():
        return None
    resolved_post_dir = post_dir.resolve()
    for cand in sorted(post_dir.glob(f"item_{idx}.*")):
        try:
            if cand.is_symlink() or not cand.is_file():
                continue
            if cand.resolve().is_relative_to(resolved_post_dir):
                return cand
        except OSError:
            continue
    return None


def _list_all_cached_items(post_dir: Path) -> list[Path]:
    if not post_dir.exists():
        return []
    resolved_post_dir = post_dir.resolve()
    matched: list[tuple[int, Path]] = []
    for cand in post_dir.iterdir():
        m = CACHED_ITEM_RE.match(cand.name)
        if not m or cand.is_symlink() or not cand.is_file():
            continue
        try:
            if cand.resolve().is_relative_to(resolved_post_dir):
                matched.append((int(m.group(1)), cand))
        except OSError:
            continue
    matched.sort(key=lambda pair: pair[0])
    return [p for _idx, p in matched]


def _guess_extension(url: str, kind: str, content_type: str = "") -> str:
    parsed = urlsplit(url)
    ext = Path(parsed.path).suffix.lower()
    if ext in VIDEO_EXTENSIONS or ext in IMAGE_EXTENSIONS:
        return ext
    ct = content_type.lower()
    if "video" in ct or kind == "video":
        return ".mp4"
    if "png" in ct:
        return ".png"
    if "webp" in ct:
        return ".webp"
    return ".jpg"


def cache_media_items(
    post_id: str,
    media_urls: list[Any],
    cache_root: Path,
    *,
    timeout_seconds: float = 20.0,
    max_download_bytes: int = 50 * 1024 * 1024,
    max_redirects: int = 5,
    trusted_local_roots: Sequence[Path] | None = None,
    allowed_host_suffixes: Sequence[str] | None = DEFAULT_MEDIA_HOST_SUFFIXES,
    local_only_mode: bool = False,
    resolve_dns: Callable[[str, int], list[str]] | None = None,
    http_client: httpx.Client | None = None,
    status_out: dict[str, int] | None = None,
    asset_db: Any = None,
) -> list[tuple[Path, str]]:
    """
    Reuses validated cached files in cache_root/{post_id}/ (especially in local_only_mode),
    copies explicitly trusted local fixture media when permitted, or downloads validated
    remote media when not in local_only_mode. Arbitrary paths and unsafe URLs are rejected.
    """
    log = get_stage_logger("media_cache", post_id=post_id)
    post_dir = _safe_post_cache_dir(cache_root, post_id)
    post_dir.mkdir(parents=True, exist_ok=True)
    cached: list[tuple[Path, str]] = []
    roots = list(trusted_local_roots or [])
    counts = {"missing": 0, "invalid": 0}

    if not media_urls and local_only_mode:
        # Reuse any validated cached item_* files already in this post's cache directory
        for cand in _list_all_cached_items(post_dir):
            try:
                sig_kind, _ext = validate_cached_media_file(cand, max_bytes=max_download_bytes)
                cached.append((cand, sig_kind))
            except MediaSecurityError as exc:
                counts["invalid"] += 1
                log.warning("Rejected invalid cached media file", extra={"file": cand.name, "error": str(exc)})
        if status_out is not None:
            status_out.update(counts)
        return cached

    for idx, item in enumerate(media_urls):
        if isinstance(item, str):
            url = item.strip()
            kind = "unknown"
        elif isinstance(item, dict):
            url = str(item.get("url") or "").strip()
            kind = str(item.get("kind") or "unknown")
        else:
            continue

        if not url:
            continue

        parts = urlsplit(url)
        if parts.scheme.lower() not in ALLOWED_SCHEMES:
            trusted_file = _is_trusted_local_file(url, roots)
            if trusted_file is not None:
                try:
                    sig_kind, sig_ext = validate_cached_media_file(trusted_file, max_bytes=max_download_bytes)
                    sha = compute_file_sha256(trusted_file)
                    dest = (
                        post_dir / f"asset_{idx}_{sha[:12]}{trusted_file.suffix.lower() or sig_ext}"
                        if asset_db is not None
                        else post_dir / f"item_{idx}{trusted_file.suffix.lower() or sig_ext}"
                    )
                    if trusted_file.resolve() != dest.resolve():
                        shutil.copy2(trusted_file, dest)
                    if asset_db is not None:
                        import hashlib

                        asset_db.upsert_media_asset(
                            post_id=post_id,
                            asset_index=idx,
                            kind=sig_kind,
                            source_url=url,
                            canonical_url_hash=hashlib.sha256(url.encode("utf-8")).hexdigest(),
                            sha256=sha,
                            mime_type=None,
                            size_bytes=dest.stat().st_size,
                            local_path=str(dest),
                            validated=True,
                        )
                    cached.append((dest, sig_kind))
                except MediaSecurityError as exc:
                    counts["invalid"] += 1
                    log.warning("Rejected invalid trusted fixture media", extra={"url": url[:200], "error": str(exc)})
            else:
                counts["invalid"] += 1
                log.warning("Rejected untrusted local path or unsupported media scheme", extra={"url": url[:200]})
            continue

        import hashlib

        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()
        existing_for_idx = [a for a in (asset_db.list_media_assets(post_id) if asset_db is not None else []) if int(a["asset_index"]) == idx]
        matched_asset = next((a for a in existing_for_idx if a["canonical_url_hash"] == url_hash), None)
        reused = False

        if matched_asset is not None:
            safe_path = _safe_child_in_dir(post_dir, Path(str(matched_asset["local_path"])))
            if safe_path is not None:
                try:
                    sig_kind, _ext = validate_cached_media_file(safe_path, max_bytes=max_download_bytes)
                    if compute_file_sha256(safe_path) == matched_asset["sha256"]:
                        log.info("Reused content-verified cached media", extra={"file": safe_path.name, "kind": sig_kind})
                        cached.append((safe_path, sig_kind))
                        reused = True
                except MediaSecurityError as exc:
                    counts["invalid"] += 1
                    log.warning("Rejected invalid cached asset", extra={"file": safe_path.name, "error": str(exc)})
                    if local_only_mode:
                        continue
        if reused:
            continue

        # Only fall back to index-based filename reuse when no conflicting URL hash was previously recorded
        # OR when running in strict local_only_mode offline.
        if not existing_for_idx or local_only_mode:
            existing_cached = _find_cached_item_for_index(post_dir, idx)
            if existing_cached is not None:
                try:
                    sig_kind, _ext = validate_cached_media_file(existing_cached, max_bytes=max_download_bytes)
                    sha = compute_file_sha256(existing_cached)
                    if asset_db is not None and not existing_for_idx:
                        asset_db.upsert_media_asset(
                            post_id=post_id,
                            asset_index=idx,
                            kind=sig_kind,
                            source_url=url,
                            canonical_url_hash=url_hash,
                            sha256=sha,
                            mime_type=None,
                            size_bytes=existing_cached.stat().st_size,
                            local_path=str(existing_cached),
                            validated=True,
                        )
                    log.info("Reused existing cached media", extra={"file": existing_cached.name, "kind": sig_kind})
                    cached.append((existing_cached, sig_kind))
                    continue
                except MediaSecurityError as exc:
                    counts["invalid"] += 1
                    log.warning(
                        "Rejected invalid cached media file",
                        extra={"file": existing_cached.name, "error": str(exc)},
                    )
                    if local_only_mode:
                        continue

        if local_only_mode:
            counts["missing"] += 1
            log.info("LOCAL_ONLY_MODE enabled and no valid cached media found; skipping remote URL", extra={"url": url[:200]})
            continue

        try:
            data, inferred_kind, ext = download_media_safely(
                url,
                timeout_seconds=timeout_seconds,
                max_bytes=max_download_bytes,
                max_redirects=max_redirects,
                declared_kind=kind,
                allowed_host_suffixes=allowed_host_suffixes,
                resolve_dns=resolve_dns,
                client=http_client,
            )
            data_sha256 = hashlib.sha256(data).hexdigest()
            dest = (
                post_dir / f"asset_{idx}_{data_sha256[:12]}{ext}"
                if asset_db is not None
                else post_dir / f"item_{idx}{ext}"
            )
            dest.write_bytes(data)
            if asset_db is not None:
                asset_db.upsert_media_asset(
                    post_id=post_id,
                    asset_index=idx,
                    kind=inferred_kind,
                    source_url=url,
                    canonical_url_hash=url_hash,
                    sha256=data_sha256,
                    mime_type=None,
                    size_bytes=len(data),
                    local_path=str(dest),
                    validated=True,
                )
            cached.append((dest, inferred_kind))
        except Exception as exc:
            counts["missing"] += 1
            log.warning("Blocked or failed media download", extra={"url": url[:200], "error": str(exc)})

    if status_out is not None:
        status_out.update(counts)
    return cached


def extract_video_frames_and_audio(
    video_path: Path,
    output_dir: Path,
    *,
    post_id: str | None = None,
    min_frames: int = 3,
    max_frames: int = 10,
) -> tuple[list[Path], Path | None, float, list[float]]:
    """Extracts uniformly spaced frames (as JPEGs) and 16kHz mono WAV audio using PyAV."""
    log = get_stage_logger("video_extract", post_id=post_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    try:
        import av  # type: ignore
    except ImportError:
        log.warning("PyAV (av) not installed; skipping video frame/audio decoding")
        return [], None, 0.0, []

    frame_paths: list[Path] = []
    timestamps: list[float] = []
    audio_path: Path | None = None
    duration = 0.0

    try:
        with av.open(str(video_path)) as container:
            if container.duration:
                duration = float(container.duration) / float(av.time_base)

            video_stream = next((s for s in container.streams if s.type == "video"), None)
            if video_stream is not None:
                if duration <= 0 and video_stream.duration and video_stream.time_base:
                    duration = float(video_stream.duration * video_stream.time_base)

                decoded_frames: list[tuple[float, Image.Image]] = []
                for frame in container.decode(video_stream):
                    t = float(frame.time) if frame.time is not None else float(len(decoded_frames)) * 0.1
                    decoded_frames.append((t, frame.to_image()))

                if decoded_frames:
                    if duration <= 0:
                        duration = max(decoded_frames[-1][0], 1.0)
                    target_count = min(
                        len(decoded_frames),
                        compute_frame_sample_count(duration, min_frames=min_frames, max_frames=max_frames),
                    )
                    if target_count == 1:
                        indices = [0]
                    else:
                        indices = sorted(
                            {
                                int(round(i * (len(decoded_frames) - 1) / (target_count - 1)))
                                for i in range(target_count)
                            }
                        )
                    for idx_num, frame_idx in enumerate(indices):
                        ts, pil_img = decoded_frames[frame_idx]
                        out_img = frames_dir / f"{video_path.stem}_frame_{idx_num:02d}.jpg"
                        pil_img.convert("RGB").save(out_img, format="JPEG", quality=90)
                        frame_paths.append(out_img)
                        timestamps.append(round(ts, 2))

        with av.open(str(video_path)) as container:
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if audio_stream is not None:
                resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
                pcm_chunks: list[bytes] = []
                for packet in container.demux(audio_stream):
                    for frame in packet.decode():
                        resampled = resampler.resample(frame)
                        for r_frame in resampled:
                            arr = r_frame.to_ndarray()
                            pcm_chunks.append(np.asarray(arr, dtype=np.int16).tobytes())
                if pcm_chunks:
                    audio_path = output_dir / f"{video_path.stem}_audio.wav"
                    with wave.open(str(audio_path), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(16000)
                        wf.writeframes(b"".join(pcm_chunks))
    except Exception as exc:
        log.warning("Failed decoding video with PyAV", extra={"error": str(exc), "video": str(video_path)})

    return frame_paths, audio_path, round(duration, 2), timestamps


def compute_unavailable_layers_for_media(
    post: dict[str, Any],
    *,
    video_paths: Sequence[Path],
    image_paths: Sequence[Path],
    missing_media_count: int = 0,
    invalid_media_count: int = 0,
) -> list[str]:
    media_urls = post.get("media_urls") or []
    media_type = str(post.get("media_type") or "unknown").lower()
    raw_captured = post.get("raw_captured") or {}
    unsupported_media = list(post.get("unsupported_media") or raw_captured.get("unsupported_media") or [])
    expects_video = (
        media_type in ("video", "reel")
        or any(isinstance(m, dict) and str(m.get("kind") or "").lower() == "video" for m in media_urls)
        or any(isinstance(u, dict) and str(u.get("kind") or "").lower() == "video" for u in unsupported_media)
    )
    expects_any_media = bool(media_urls) or bool(unsupported_media) or media_type in ("image", "carousel", "video", "reel")

    unavailable: list[str] = []
    if expects_video:
        if not video_paths:
            if image_paths:
                unavailable.extend(["thumbnail_only", "video_frames", "audio_classification", "audio_transcription"])
            else:
                unavailable.extend(["visual_analysis", "ocr", "video_frames", "audio_classification", "audio_transcription"])
        else:
            if not image_paths:
                unavailable.extend(["visual_analysis", "ocr", "video_frames"])
            if missing_media_count > 0 or invalid_media_count > 0 or unsupported_media:
                unavailable.append("partial_media_extraction")
    elif expects_any_media:
        if not image_paths:
            unavailable.extend(["visual_analysis", "ocr"])
        elif missing_media_count > 0 or invalid_media_count > 0 or unsupported_media:
            unavailable.append("partial_media_extraction")

    return list(dict.fromkeys(unavailable))


def prepare_post_media(
    post: dict[str, Any],
    cache_root: Path,
    *,
    min_frames: int = 3,
    max_frames: int = 10,
    timeout_seconds: float = 20.0,
    max_download_bytes: int = 50 * 1024 * 1024,
    max_redirects: int = 5,
    trusted_local_roots: Sequence[Path] | None = None,
    allowed_host_suffixes: Sequence[str] | None = DEFAULT_MEDIA_HOST_SUFFIXES,
    local_only_mode: bool = False,
    resolve_dns: Callable[[str, int], list[str]] | None = None,
    http_client: httpx.Client | None = None,
    asset_db: Any = None,
) -> MediaExtractionResult:
    """
    Caches/reuses images, carousel slides, and sampled video frames + audio for a post,
    and records unavailable analysis layers when expected media is missing or invalid.
    """
    post_id = post["id"]
    media_urls = post.get("media_urls") or []
    counts: dict[str, int] = {"missing": 0, "invalid": 0}

    cached = cache_media_items(
        post_id,
        media_urls,
        cache_root,
        timeout_seconds=timeout_seconds,
        max_download_bytes=max_download_bytes,
        max_redirects=max_redirects,
        trusted_local_roots=trusted_local_roots,
        allowed_host_suffixes=allowed_host_suffixes,
        local_only_mode=local_only_mode,
        resolve_dns=resolve_dns,
        http_client=http_client,
        status_out=counts,
        asset_db=asset_db,
    )
    result = MediaExtractionResult(
        missing_media_count=counts["missing"],
        invalid_media_count=counts["invalid"],
    )
    post_dir = _safe_post_cache_dir(cache_root, post_id)

    for path, kind in cached:
        result.media_paths.append(path)
        if kind == "video":
            result.video_paths.append(path)
            frames, audio_path, duration, timestamps = extract_video_frames_and_audio(
                path,
                post_dir,
                post_id=post_id,
                min_frames=min_frames,
                max_frames=max_frames,
            )
            result.image_paths.extend(frames)
            result.frame_timestamps.extend(timestamps)
            result.video_duration_seconds = max(result.video_duration_seconds, duration)
            if audio_path and result.audio_path is None:
                result.audio_path = audio_path
        else:
            result.image_paths.append(path)

    result.unavailable_layers = compute_unavailable_layers_for_media(
        post,
        video_paths=result.video_paths,
        image_paths=result.image_paths,
        missing_media_count=counts["missing"],
        invalid_media_count=counts["invalid"],
    )
    return result
