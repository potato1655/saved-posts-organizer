"""Audio classification (speech vs. background music) and gated faster-whisper transcription."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.logging_setup import get_stage_logger


@dataclass
class AudioAnalysisResult:
    classification: str  # speech | background_music | mixed | silence | none
    transcript: str
    speech_ratio: float = 0.0
    reason: str = ""


TRENDING_MUSIC_HINTS = (
    "trending audio",
    "original sound -",
    "background music",
    "remix",
    "sped up",
    "slowed + reverb",
    "audio by",
    "song:",
)


def classify_audio_waveform(wav_path: Path) -> tuple[str, float, str]:
    """
    Lightweight DSP heuristic distinguishing silence, speech, and steady/harmonic background music.
    Speech has bursty syllabic energy modulation & speech-band (300-3400 Hz) concentration;
    steady background music has flatter RMS envelope & high continuous energy across frames.
    """
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if not raw or n_frames == 0:
        return "silence", 0.0, "Empty audio track"

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms_total = float(np.sqrt(np.mean(samples**2)))
    if rms_total < 0.005:
        return "silence", 0.0, "Very low RMS energy (silent)"

    # Split into 100ms windows to measure envelope variability (syllabic pauses vs continuous music)
    win = max(1, int(sr * 0.1))
    trimmed = samples[: (len(samples) // win) * win]
    if len(trimmed) < win * 3:
        return "speech", 0.5, "Short audio clip treated as potential speech"

    frames = trimmed.reshape(-1, win)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    mean_rms = float(np.mean(frame_rms))
    std_rms = float(np.std(frame_rms))
    cv = std_rms / (mean_rms + 1e-6)  # Coefficient of variation

    # Estimate speech-band ratio via FFT
    fft_vals = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    speech_band = (freqs >= 300.0) & (freqs <= 3400.0)
    total_energy = float(np.sum(fft_vals**2)) + 1e-9
    speech_band_ratio = float(np.sum(fft_vals[speech_band] ** 2)) / total_energy

    # Pure steady tones / continuous music have low envelope variation (cv < 0.35)
    if cv < 0.32 and speech_band_ratio < 0.85:
        return "background_music", round(speech_band_ratio, 3), f"Continuous envelope (cv={cv:.2f}) indicates music"

    if cv >= 0.40 and speech_band_ratio >= 0.45:
        return "speech", round(speech_band_ratio, 3), f"Modulated envelope (cv={cv:.2f}) indicates speech"

    return "mixed", round(speech_band_ratio, 3), f"Mixed audio characteristics (cv={cv:.2f})"


_WHISPER_MODEL_CACHE: dict[tuple[str, str, bool], Any] = {}


def transcribe_with_faster_whisper(
    wav_path: Path,
    model_size: str = "tiny",
    device: str = "cpu",
    *,
    local_files_only: bool = False,
) -> str:
    from faster_whisper import WhisperModel  # type: ignore

    key = (model_size, device, local_files_only)
    model = _WHISPER_MODEL_CACHE.get(key)
    if model is None:
        model = WhisperModel(
            model_size,
            device=device,
            compute_type="int8",
            local_files_only=local_files_only,
        )
        _WHISPER_MODEL_CACHE[key] = model

    segments, _info = model.transcribe(str(wav_path), vad_filter=True)
    text_parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
    return " ".join(text_parts)


def analyze_post_audio(
    post: dict[str, Any],
    audio_path: Path | None,
    *,
    whisper_model: str = "tiny",
    whisper_device: str = "cpu",
    local_only_mode: bool = False,
    media_unavailable: bool = False,
    transcribe_fn: Callable[[Path], str] | None = None,
) -> AudioAnalysisResult:
    """
    Classifies audio as speech vs. background_music.
    If classified as a trending song / background music, tags 'background_music' and
    does NOT transcribe lyrics as post content.
    """
    log = get_stage_logger("audio", post_id=post.get("id"))
    raw = post.get("raw_captured") or {}
    audio_meta = str(raw.get("audio_title") or raw.get("music") or "").lower()
    caption_lower = str(post.get("caption") or "").lower()

    # Explicit metadata hint for trending song with no spoken narration
    if raw.get("is_trending_audio") is True or any(h in audio_meta for h in TRENDING_MUSIC_HINTS):
        if not raw.get("has_spoken_narration"):
            log.info("Tagged audio as background_music from trending audio metadata; skipping STT")
            return AudioAnalysisResult(
                classification="background_music",
                transcript="",
                speech_ratio=0.0,
                reason="Trending song / music metadata detected; lyrics excluded from post content.",
            )

    if audio_path is None or not audio_path.exists():
        # Check if fixture provided a pre-extracted transcript or audio tag
        if raw.get("audio_classification") == "background_music" or "trending song" in caption_lower:
            return AudioAnalysisResult(
                classification="background_music",
                transcript="",
                reason="No local audio stream; metadata indicates background_music.",
            )
        if media_unavailable:
            return AudioAnalysisResult(
                classification="unavailable",
                transcript="",
                reason="Video/audio media missing or invalid; audio classification and transcription unavailable.",
            )
        return AudioAnalysisResult(classification="none", transcript="", reason="No audio stream present")

    classification, speech_ratio, reason = classify_audio_waveform(audio_path)
    if classification in ("background_music", "silence"):
        log.info("Skipping transcription", extra={"classification": classification, "reason": reason})
        return AudioAnalysisResult(
            classification=classification,
            transcript="",
            speech_ratio=speech_ratio,
            reason=reason,
        )

    # Speech or mixed detected -> transcribe with faster-whisper
    transcript = ""
    try:
        if transcribe_fn is not None:
            transcript = transcribe_fn(audio_path).strip()
        else:
            transcript = transcribe_with_faster_whisper(
                audio_path,
                model_size=whisper_model,
                device=whisper_device,
                local_files_only=local_only_mode,
            ).strip()
    except ImportError:
        log.warning("faster-whisper not installed; speech detected but transcription skipped")
    except Exception as exc:
        log.warning("Transcription failed", extra={"error": str(exc)})

    log.info("Audio stage complete", extra={"classification": classification, "transcript_chars": len(transcript)})
    return AudioAnalysisResult(
        classification=classification,
        transcript=transcript,
        speech_ratio=speech_ratio,
        reason=reason,
    )
