"""On-screen text OCR stage with RapidOCR / Tesseract / PaddleOCR support and deduplication."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.logging_setup import get_stage_logger


@dataclass
class OCRResult:
    combined_text: str
    per_image: dict[str, str] = field(default_factory=dict)
    engine_used: str = "none"


def _run_rapidocr(image_path: Path) -> str:
    from rapidocr_onnxruntime import RapidOCR  # type: ignore

    engine = _get_rapidocr_instance()
    result, _ = engine(str(image_path))
    if not result:
        return ""
    lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
    return "\n".join(lines)


_RAPIDOCR_SINGLETON = None


def _get_rapidocr_instance():
    global _RAPIDOCR_SINGLETON
    if _RAPIDOCR_SINGLETON is None:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        _RAPIDOCR_SINGLETON = RapidOCR()
    return _RAPIDOCR_SINGLETON


def _run_tesseract(image_path: Path) -> str:
    import pytesseract  # type: ignore
    from PIL import Image

    with Image.open(image_path) as img:
        return pytesseract.image_to_string(img).strip()


def _select_ocr_fn(preferred: str = "auto") -> tuple[str, Callable[[Path], str] | None]:
    pref = preferred.lower().strip()
    if pref in ("auto", "rapidocr"):
        try:
            import rapidocr_onnxruntime  # type: ignore  # noqa: F401

            return "rapidocr", _run_rapidocr
        except ImportError:
            if pref == "rapidocr":
                return "none", None

    if pref in ("auto", "tesseract"):
        if shutil.which("tesseract"):
            try:
                import pytesseract  # type: ignore  # noqa: F401

                return "tesseract", _run_tesseract
            except ImportError:
                pass

    return "none", None


def extract_ocr_from_images(
    image_paths: list[Path],
    *,
    post_id: str | None = None,
    preferred_engine: str = "auto",
    ocr_fn: Callable[[Path], str] | None = None,
) -> OCRResult:
    """Runs OCR across images/slides/frames and deduplicates repeated lines."""
    log = get_stage_logger("ocr", post_id=post_id)
    if not image_paths:
        return OCRResult(combined_text="", per_image={}, engine_used="none")

    if ocr_fn is not None:
        engine_name = "custom"
        runner = ocr_fn
    else:
        engine_name, runner = _select_ocr_fn(preferred_engine)

    if runner is None:
        log.info("No OCR engine available; skipping OCR stage")
        return OCRResult(combined_text="", per_image={}, engine_used="none")

    per_image: dict[str, str] = {}
    seen_lines: set[str] = set()
    ordered_lines: list[str] = []

    for img_path in image_paths:
        if not img_path.exists():
            continue
        try:
            text = runner(img_path).strip()
        except Exception as exc:
            log.warning("OCR failed for image", extra={"image": str(img_path), "error": str(exc)})
            text = ""
        per_image[img_path.name] = text
        for raw_line in text.splitlines():
            line = raw_line.strip()
            norm = " ".join(line.lower().split())
            if norm and norm not in seen_lines:
                seen_lines.add(norm)
                ordered_lines.append(line)

    combined = "\n".join(ordered_lines)
    log.info("OCR stage complete", extra={"engine": engine_name, "images": len(per_image), "chars": len(combined)})
    return OCRResult(combined_text=combined, per_image=per_image, engine_used=engine_name)
