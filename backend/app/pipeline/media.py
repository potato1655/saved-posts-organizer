"""Media caching, carousel slide collection, video frame sampling, and audio extraction."""

from __future__ import annotations

import math
import shutil
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
from PIL import Image

from app.logging_setup import get_stage_logger

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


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
    # Roughly 1 frame every 5 seconds, scaled cleanly
    estimated = int(math.ceil(duration_seconds / 5.0))
    return max(min_frames, min(max_frames, estimated))


def _guess_extension(url: str, kind: str, content_type: str = "") -> str:
    parsed = urlparse(url)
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
    timeout_seconds: float = 20.0,
) -> list[tuple[Path, str]]:
    """Downloads remote media or copies local fixture media into cache_root/{post_id}/."""
    log = get_stage_logger("media_cache", post_id=post_id)
    post_dir = cache_root / post_id
    post_dir.mkdir(parents=True, exist_ok=True)
    cached: list[tuple[Path, str]] = []

    for idx, item in enumerate(media_urls):
        if isinstance(item, str):
            url = item
            kind = "unknown"
        elif isinstance(item, dict):
            url = str(item.get("url") or "")
            kind = str(item.get("kind") or "unknown")
        else:
            continue

        if not url:
            continue

        # Local file path support for fixtures and offline testing
        local_candidate = Path(url)
        if local_candidate.exists() and local_candidate.is_file():
            ext = local_candidate.suffix.lower() or _guess_extension(url, kind)
            dest = post_dir / f"item_{idx}{ext}"
            if local_candidate.resolve() != dest.resolve():
                shutil.copy2(local_candidate, dest)
            inferred_kind = "video" if ext in VIDEO_EXTENSIONS else "image"
            cached.append((dest, inferred_kind))
            continue

        if not (url.startswith("http://") or url.startswith("https://")):
            log.warning("Skipping unsupported media URL", extra={"url": url})
            continue

        try:
            with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
                resp = client.get(url)
                resp.raise_for_status()
                ext = _guess_extension(url, kind, resp.headers.get("content-type", ""))
                dest = post_dir / f"item_{idx}{ext}"
                dest.write_bytes(resp.content)
                inferred_kind = "video" if (ext in VIDEO_EXTENSIONS or kind == "video") else "image"
                cached.append((dest, inferred_kind))
        except Exception as exc:
            log.warning("Failed to download media item", extra={"url": url, "error": str(exc)})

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

        # Re-open cleanly for audio extraction to 16kHz mono WAV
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
) -> MediaExtractionResult:
    """Caches all images, carousel slides, and sampled video frames + audio for a post."""
    post_id = post["id"]
    cached = cache_media_items(post_id, post.get("media_urls", []), cache_root)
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
