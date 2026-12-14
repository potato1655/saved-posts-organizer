"""Milestone 4 tests: video frame sampling, carousel slides, OCR, audio classification, and reconciliation."""

from __future__ import annotations

import math
from pathlib import Path
import wave

import av
import numpy as np
from PIL import Image, ImageDraw

from app.config import Settings
from app.db import Database
from app.models import PostCaptureRequest
from app.pipeline.audio import analyze_post_audio, classify_audio_waveform
from app.pipeline.media import compute_frame_sample_count, extract_video_frames_and_audio
from app.pipeline.ocr import extract_ocr_from_images
from app.pipeline.runner import run_post_analysis
from app.providers.router import ProviderRouter


def _create_synthetic_mp4(path: Path, duration_sec: float = 4.0, speech_like: bool = True) -> Path:
    fps = 10
    total_frames = int(duration_sec * fps)
    sr = 16000

    with av.open(str(path), mode="w") as container:
        vstream = container.add_stream("mpeg4", rate=fps)
        vstream.width = 160
        vstream.height = 120
        vstream.pix_fmt = "yuv420p"

        astream = container.add_stream("aac", rate=sr)
        astream.layout = "mono"

        for i in range(total_frames):
            color = ((i * 25) % 255, (i * 40) % 255, 180)
            img = Image.new("RGB", (160, 120), color=color)
            frame = av.VideoFrame.from_image(img)
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)

        # Generate audio chunks
        samples_per_chunk = 1024
        total_samples = int(duration_sec * sr)
        t = np.arange(total_samples, dtype=np.float32) / sr
        if speech_like:
            # Bursty speech-band (600 Hz + 1200 Hz) with syllabic on/off pauses
            envelope = np.where((np.sin(2 * math.pi * 2.5 * t) > 0.1), 0.7, 0.02)
            signal = envelope * (0.6 * np.sin(2 * math.pi * 650 * t) + 0.4 * np.sin(2 * math.pi * 1300 * t))
        else:
            # Continuous steady multi-harmonic music tone (440 + 4400 Hz)
            signal = 0.5 * np.sin(2 * math.pi * 440 * t) + 0.35 * np.sin(2 * math.pi * 4500 * t)

        pcm = (np.clip(signal, -1.0, 1.0) * 32767).astype(np.int16)
        for start in range(0, len(pcm), samples_per_chunk):
            chunk = pcm[start : start + samples_per_chunk]
            if len(chunk) < samples_per_chunk:
                chunk = np.pad(chunk, (0, samples_per_chunk - len(chunk)))
            aframe = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
            aframe.sample_rate = sr
            for pkt in astream.encode(aframe):
                container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)

    return path


def _create_text_image(path: Path, text: str) -> Path:
    img = Image.new("RGB", (480, 160), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((25, 60), text, fill=(0, 0, 0))
    img.save(path, format="PNG")
    return path


def test_frame_sample_scaling():
    assert compute_frame_sample_count(4.0, min_frames=3, max_frames=10) == 3
    assert compute_frame_sample_count(25.0, min_frames=3, max_frames=10) == 5
    assert compute_frame_sample_count(90.0, min_frames=3, max_frames=10) == 10


def test_video_frame_and_audio_extraction(tmp_path: Path):
    mp4 = _create_synthetic_mp4(tmp_path / "reel.mp4", duration_sec=3.0, speech_like=True)
    frames, wav_path, duration, timestamps = extract_video_frames_and_audio(
        mp4, tmp_path / "out", min_frames=3, max_frames=10
    )
    assert len(frames) == 3
    assert all(f.exists() for f in frames)
    assert wav_path is not None and wav_path.exists()
    assert duration >= 2.0
    assert len(timestamps) == 3

    classification, _ratio, _reason = classify_audio_waveform(wav_path)
    assert classification in ("speech", "mixed")


def test_background_music_skips_transcription(tmp_path: Path):
    wav_path = tmp_path / "music.wav"
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    signal = 0.5 * np.sin(2 * math.pi * 440 * t) + 0.35 * np.sin(2 * math.pi * 4500 * t)
    pcm = (signal * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    called = {"transcribe": False}

    def fake_transcribe(_p: Path) -> str:
        called["transcribe"] = True
        return "These lyrics should never be transcribed"

    res = analyze_post_audio(
        {"id": "p1", "caption": "Workout reel", "raw_captured": {}},
        wav_path,
        transcribe_fn=fake_transcribe,
    )
    assert res.classification == "background_music"
    assert res.transcript == ""
    assert called["transcribe"] is False


def test_ocr_extracts_text_and_deduplicates(tmp_path: Path):
    img1 = _create_text_image(tmp_path / "slide1.png", "SOURDOUGH RECIPE 101")
    img2 = _create_text_image(tmp_path / "slide2.png", "SOURDOUGH RECIPE 101")
    res = extract_ocr_from_images([img1, img2], preferred_engine="auto")
    assert res.engine_used in ("rapidocr", "tesseract")
    assert "SOURDOUGH" in res.combined_text.upper()
    assert len(res.combined_text.splitlines()) <= 2


def test_full_pipeline_mismatch_and_debug_artifacts(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "test.db"),
        media_cache_dir=str(tmp_path / "media_cache"),
        debug_output_dir=str(tmp_path / "debug_output"),
        trusted_local_media_roots=[str(tmp_path)],
        llm_provider="mock",
        debug_mode=True,
    )
    router = ProviderRouter(settings=settings, db=db)

    mp4 = _create_synthetic_mp4(tmp_path / "clip.mp4", duration_sec=2.0, speech_like=True)
    post, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/reel/MISMATCH1/",
            author="news_reposter",
            caption="Breaking news happening today!",
            top_comments=[{"author": "fact_watcher", "text": "Old footage from 2019, not today!"}],
            media_urls=[{"url": str(mp4), "kind": "video", "index": 0}],
            media_type="reel",
        )
    )

    analyzed = run_post_analysis(
        db,
        settings,
        router,
        post["id"],
        ocr_fn=lambda _p: "ARCHIVE 2019",
        transcribe_fn=lambda _p: "This clip was filmed years ago.",
    )

    assert analyzed["status"] == "analyzed"
    assert analyzed["signals_mismatch"] is True
    assert analyzed["ocr_text"] == "ARCHIVE 2019"
    assert analyzed["transcript"] == "This clip was filmed years ago."
    assert len(analyzed["visual_descriptions"]) >= 1

    dbg_dir = tmp_path / "debug_output" / post["id"]
    assert (dbg_dir / "frames.json").exists()
    assert (dbg_dir / "ocr.txt").exists()
    assert (dbg_dir / "transcript.txt").exists()
    assert (dbg_dir / "reconcile_raw.json").exists()


def test_low_confidence_routes_to_needs_review(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "test.db"),
        media_cache_dir=str(tmp_path / "media_cache"),
        debug_output_dir=str(tmp_path / "debug_output"),
        llm_provider="mock",
        confidence_threshold=0.55,
    )
    router = ProviderRouter(settings=settings, db=db)

    post, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/LOWCONF1/",
            caption="Ambiguous post with no clear topic",
            media_type="text",
        )
    )

    analyzed = run_post_analysis(db, settings, router, post["id"])
    assert analyzed["confidence"] < 0.55
    assert analyzed["status"] == "needs_review"


def _create_silent_mp4(path: Path, duration_sec: float = 2.0) -> Path:
    fps = 5
    total_frames = int(duration_sec * fps)
    with av.open(str(path), mode="w") as container:
        vstream = container.add_stream("mpeg4", rate=fps)
        vstream.width = 96
        vstream.height = 96
        vstream.pix_fmt = "yuv420p"
        for i in range(total_frames):
            img = Image.new("RGB", (96, 96), color=(i * 20 % 255, 140, 200))
            frame = av.VideoFrame.from_image(img)
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)
    return path


def test_reel_and_image_unavailable_layer_detection(tmp_path: Path):
    db = Database(tmp_path / "layers.db")
    db.init_schema()
    cache_dir = tmp_path / "media_cache"
    settings = Settings(
        db_path=str(tmp_path / "layers.db"),
        media_cache_dir=str(cache_dir),
        debug_output_dir=str(tmp_path / "dbg"),
        trusted_local_media_roots=[str(tmp_path)],
        llm_provider="mock",
        embedding_backend="hash",
    )
    router = ProviderRouter(settings=settings, db=db)

    thumb_path = tmp_path / "thumb.jpg"
    Image.new("RGB", (64, 64), color=(50, 120, 200)).save(thumb_path, format="JPEG")

    # 1. Reel with thumbnail only
    p_thumb, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/reel/REEL_THUMB_ONLY/",
            caption="Quick cooking recipe reel",
            media_urls=[{"url": str(thumb_path), "kind": "image", "index": 0}],
            unsupported_media=[{"kind": "video", "scheme": "blob"}],
            media_type="reel",
        )
    )
    res_thumb = run_post_analysis(db, settings, router, p_thumb["id"], ocr_fn=lambda _p: "THUMB OCR")
    assert len(res_thumb["visual_descriptions"]) >= 1
    assert res_thumb["ocr_text"] == "THUMB OCR"
    assert res_thumb["audio_classification"] == "unavailable"
    assert set(res_thumb["unavailable_layers"]) == {
        "thumbnail_only",
        "video_frames",
        "audio_classification",
        "audio_transcription",
    }
    assert "Thumbnail-only analysis" in res_thumb["ai_summary"]

    # 2. Reel with video and audio
    mp4_av = _create_synthetic_mp4(tmp_path / "reel_av.mp4", duration_sec=2.0, speech_like=True)
    p_av, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/reel/REEL_AV/",
            caption="Reel with speech",
            media_urls=[{"url": str(mp4_av), "kind": "video", "index": 0}],
            media_type="reel",
        )
    )
    res_av = run_post_analysis(
        db,
        settings,
        router,
        p_av["id"],
        ocr_fn=lambda _p: "",
        transcribe_fn=lambda _p: "Spoken words",
    )
    assert res_av["unavailable_layers"] == []
    assert res_av["transcript"] == "Spoken words"

    # 3. Reel with video but legitimately no audio track
    mp4_silent = _create_silent_mp4(tmp_path / "reel_silent.mp4", duration_sec=2.0)
    p_silent, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/reel/REEL_SILENT/",
            caption="Silent timelapse reel",
            media_urls=[{"url": str(mp4_silent), "kind": "video", "index": 0}],
            media_type="reel",
        )
    )
    res_silent = run_post_analysis(db, settings, router, p_silent["id"], ocr_fn=lambda _p: "")
    assert res_silent["unavailable_layers"] == []
    assert res_silent["audio_classification"] == "none"

    # 4. Reel with no available media
    p_none, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/reel/REEL_NO_MEDIA/",
            caption="Reel with no media",
            media_urls=[],
            media_type="reel",
        )
    )
    res_none = run_post_analysis(db, settings, router, p_none["id"])
    assert set(res_none["unavailable_layers"]) == {
        "visual_analysis",
        "ocr",
        "video_frames",
        "audio_classification",
        "audio_transcription",
    }
    assert res_none["audio_classification"] == "unavailable"

    # 5. Regular image post is not marked as missing video
    p_img, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/IMG_ONLY/",
            caption="Regular photo post",
            media_urls=[{"url": str(thumb_path), "kind": "image", "index": 0}],
            media_type="image",
        )
    )
    res_img = run_post_analysis(db, settings, router, p_img["id"], ocr_fn=lambda _p: "")
    assert res_img["unavailable_layers"] == []
    assert len(res_img["visual_descriptions"]) >= 1
