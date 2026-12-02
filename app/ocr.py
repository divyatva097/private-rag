"""Reading text from images (OCR) with Tesseract. Everything runs on this computer."""
from __future__ import annotations

import io
import os
import shutil
from pathlib import Path

import pytesseract
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# Refuse absurdly large images instead of exhausting memory ("decompression bombs").
Image.MAX_IMAGE_PIXELS = 80_000_000

_WINDOWS_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
_TARGET_SIZE = 1600  # small images are enlarged so their longest side is about this many pixels


def configure(tesseract_cmd: str = "") -> None:
    """Tell pytesseract where the Tesseract program is."""
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    elif not shutil.which("tesseract") and os.path.exists(_WINDOWS_DEFAULT):
        pytesseract.pytesseract.tesseract_cmd = _WINDOWS_DEFAULT


def status() -> dict:
    """Is Tesseract installed and reachable?"""
    try:
        version = str(pytesseract.get_tesseract_version())
    except Exception:
        return {
            "status": "missing",
            "detail": "Tesseract is not installed, so images cannot be read. See Step 1.4 of the guide.",
        }
    return {"status": "ok", "detail": f"Tesseract {version}"}


def explain(error: Exception) -> str:
    """A short, useful reason for a file that could not be read."""
    if isinstance(error, pytesseract.TesseractNotFoundError):
        return status()["detail"]
    return f"{type(error).__name__}: {error}"[:300]


def _prepare(image: Image.Image) -> Image.Image:
    """Clean an image up for OCR: upright, white background, grayscale, high contrast, large enough."""
    image = ImageOps.exif_transpose(image)  # honour the rotation saved by phone cameras
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    image = ImageOps.autocontrast(image.convert("L"))
    longest = max(image.size)
    if longest < _TARGET_SIZE:
        scale = min(3.0, _TARGET_SIZE / longest)
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def read_image(image: Image.Image, languages: str = "eng") -> tuple[str, float]:
    """Return the text found in an image and Tesseract's average confidence (0 to 100)."""
    data = pytesseract.image_to_data(
        _prepare(image), lang=languages, output_type=pytesseract.Output.DICT
    )
    lines: dict[tuple[int, int, int], list[str]] = {}
    confidences = []
    for position, word in enumerate(data["text"]):
        word = word.strip()
        confidence = float(data["conf"][position])
        if not word or confidence < 0:
            continue
        key = (data["block_num"][position], data["par_num"][position], data["line_num"][position])
        lines.setdefault(key, []).append(word)
        confidences.append(confidence)

    parts, previous_paragraph = [], None
    for (block, paragraph, _), words in lines.items():
        if previous_paragraph is not None and (block, paragraph) != previous_paragraph:
            parts.append("")  # blank line between paragraphs
        parts.append(" ".join(words))
        previous_paragraph = (block, paragraph)

    text = "\n".join(parts).strip()
    confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return text, confidence


def read_image_file(path: Path, languages: str = "eng") -> tuple[str, float]:
    with Image.open(path) as image:
        image.load()
        return read_image(image, languages)


def read_image_bytes(data: bytes, languages: str = "eng") -> tuple[str, float]:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return read_image(image, languages)


def is_valid_image(data: bytes) -> bool:
    """True when the bytes decode as a real image of a sane size."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        return True
    except Exception:
        return False
