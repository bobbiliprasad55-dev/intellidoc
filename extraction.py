from __future__ import annotations

import io
import os
import shutil
from pathlib import Path
from typing import Callable

import fitz
from PIL import Image

LOW_OCR_CONFIDENCE = 60.0
MIN_USABLE_TEXT_CHARS = 20


def _ocr(image: Image.Image) -> tuple[str, float | None]:
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError("Python OCR package is missing.") from exc
    command = os.environ.get("TESSERACT_CMD") or pytesseract.pytesseract.tesseract_cmd
    resolved = shutil.which(command)
    if not resolved and Path(command).is_file():
        resolved = str(Path(command))
    if not resolved and os.name == "nt":
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
            if base:
                candidate = Path(base) / "Tesseract-OCR" / "tesseract.exe"
                if candidate.is_file():
                    resolved = str(candidate)
                    break
    if not resolved:
        raise RuntimeError("Tesseract OCR is not installed or not on PATH.")
    pytesseract.pytesseract.tesseract_cmd = resolved
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    text = pytesseract.image_to_string(image).strip()
    values = []
    for raw in data.get("conf", []):
        try:
            value = float(raw)
            if value >= 0:
                values.append(value)
        except (TypeError, ValueError):
            continue
    confidence = sum(values) / len(values) if values else None
    return text, confidence


def extract_document(data: bytes, file_type: str, progress: Callable[[int, int, str], None] | None = None) -> list[dict]:
    """Extract every page. OCR runs only where PDF text extraction is unusable."""
    if file_type in {"jpg", "jpeg", "png"}:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if progress:
                progress(0, 1)
            text, confidence = _ocr(image.convert("RGB"))
            page = {"number": 1, "text": text, "method": "ocr", "confidence": confidence,
                    "low_confidence": confidence is None or confidence < LOW_OCR_CONFIDENCE}
            if progress:
                progress(1, 1)
            return [page]

    if file_type != "pdf":
        raise ValueError("Unsupported document type.")
    pages = []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        total = len(pdf)
        for index, page in enumerate(pdf):
            if progress:
                progress(index, total)
            text = page.get_text("text").strip()
            if len("".join(text.split())) >= MIN_USABLE_TEXT_CHARS:
                pages.append({"number": index + 1, "text": text, "method": "text", "confidence": None, "low_confidence": False})
            else:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                text, confidence = _ocr(image)
                pages.append({"number": index + 1, "text": text, "method": "ocr", "confidence": confidence,
                              "low_confidence": confidence is None or confidence < LOW_OCR_CONFIDENCE})
            if progress:
                progress(index + 1, total)
    return pages
