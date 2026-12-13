"""Media caching, SSRF/signature validation, carousel slides, video frame sampling, and audio extraction."""

from __future__ import annotations

import io
import ipaddress
import math
import shutil
import socket
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urljoin, urlsplit

import httpx
import numpy as np
from PIL import Image

from app.logging_setup import get_stage_logger

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
ALLOWED_SCHEMES = {"http", "https"}
BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}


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


def default_dns_resolver(hostname: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    return list({info[4][0] for info in infos if info and len(info) >= 5 and info[4]})


def validate_media_url(
    url: str,
    *,
    resolve_dns: Callable[[str, int], list[str]] | None = None,
) -> str:
    """Validates scheme, hostname, and DNS-resolved IP addresses to prevent SSRF."""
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

    # Reject literal non-public IP addresses immediately
    try:
        ipaddress.ip_address(hostname)
        if not is_public_ip(hostname):
            raise MediaSecurityError(f"Blocked non-public IP address: {hostname}")
        return raw
    except ValueError:
        pass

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

    return raw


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


def download_media_safely(
    url: str,
    *,
    timeout_seconds: float = 20.0,
    max_bytes: int = 50 * 1024 * 1024,
    max_redirects: int = 5,
    declared_kind: str = "unknown",
    resolve_dns: Callable[[str, int], list[str]] | None = None,
    client: httpx.Client | None = None,
) -> tuple[bytes, str, str]:
    """
    Streams media over HTTP(S) with:
    - SSRF validation on initial URL and every redirect Location
    - strict byte size limit
    - Content-Type + magic-byte signature validation
    """
    current_url = validate_media_url(url, resolve_dns=resolve_dns)

    def _run_with_client(http_client: httpx.Client) -> tuple[bytes, str, str]:
        nonlocal current_url
        for _hop in range(max_redirects + 1):
            validate_media_url(current_url, resolve_dns=resolve_dns)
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

    with httpx.Client(timeout=timeout_seconds, follow_redirects=False) as own_client:
        return _run_with_client(own_client)


def _is_trusted_local_file(raw_path: str, trusted_roots: Sequence[Path]) -> Path | None:
    if not trusted_roots or not raw_path:
        return None
    # Reject explicit URL schemes like file://
    if "://" in raw_path:
        return None
    try:
        candidate = Path(raw_path).resolve(strict=True)
    except OSError:
        return None
    if not candidate.is_file():
        return None
    for root in trusted_roots:
        try:
            resolved_root = Path(root).resolve()
            if candidate.is_relative_to(resolved_root):
                return candidate
        except OSError:
            continue
    return None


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
    local_only_mode: bool = False,
    resolve_dns: Callable[[str, int], list[str]] | None = None,
    http_client: httpx.Client | None = None,
) -> list[tuple[Path, str]]:
    """
    Downloads validated remote media or copies explicitly trusted local fixture media
    into cache_root/{post_id}/. Arbitrary local paths and unsafe/internal URLs are rejected.
    """
    log = get_stage_logger("media_cache", post_id=post_id)
    post_dir = cache_root / post_id
    post_dir.mkdir(parents=True, exist_ok=True)
    cached: list[tuple[Path, str]] = []
    roots = list(trusted_local_roots or [])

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
                ext = trusted_file.suffix.lower() or _guess_extension(url, kind)
                dest = post_dir / f"item_{idx}{ext}"
                if trusted_file.resolve() != dest.resolve():
                    shutil.copy2(trusted_file, dest)
                inferred_kind = "video" if ext in VIDEO_EXTENSIONS else "image"
                cached.append((dest, inferred_kind))
            else:
                log.warning("Rejected untrusted local path or unsupported media scheme", extra={"url": url[:200]})
            continue

        if local_only_mode:
            log.info("LOCAL_ONLY_MODE enabled; skipping remote media download", extra={"url": url[:200]})
            continue

        try:
            data, inferred_kind, ext = download_media_safely(
                url,
                timeout_seconds=timeout_seconds,
                max_bytes=max_download_bytes,
                max_redirects=max_redirects,
                declared_kind=kind,
                resolve_dns=resolve_dns,
                client=http_client,
            )
            dest = post_dir / f"item_{idx}{ext}"
            dest.write_bytes(data)
            cached.append((dest, inferred_kind))
        except Exception as exc:
            log.warning("Blocked or failed media download", extra={"url": url[:200], "error": str(exc)})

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
    local_only_mode: bool = False,
) -> MediaExtractionResult:
    """Caches all images, carousel slides, and sampled video frames + audio for a post."""
    post_id = post["id"]
    cached = cache_media_items(
        post_id,
        post.get("media_urls", []),
        cache_root,
        timeout_seconds=timeout_seconds,
        max_download_bytes=max_download_bytes,
        max_redirects=max_redirects,
        trusted_local_roots=trusted_local_roots,
        local_only_mode=local_only_mode,
    )
    result = MediaExtractionResult()
    post_dir = cache_root / post_id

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

    return result
