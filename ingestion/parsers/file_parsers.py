"""
file_parsers.py
---------------
Low-level file parsers for ingestion.

Responsibilities:
- Extract raw text from supported file types
- Perform light cleaning only (no summarization)
- Fail safely (never crash ingestion)

Design goals:
- Deterministic extraction
- Minimal dependencies
- Modality-specific handling
- No ingestion decisions
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
from typing import Optional

from ingestion.logs.logger import get_logger

LOGGER = get_logger("ingestion.parsers")


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """
    Minimal, safe text cleanup.
    """
    if not text:
        return ""

    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)

    return text.strip()


# ---------------------------------------------------------------------
# Text formats
# ---------------------------------------------------------------------

def parse_txt(file_path: str) -> str:
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return _clean_text(f.read())
    except Exception as e:
        LOGGER.error("TXT parse failed (%s): %s", file_path, e)
        return ""


def parse_csv(file_path: str) -> str:
    try:
        import pandas as pd
    except ImportError:
        LOGGER.warning("pandas not installed; skipping CSV: %s", file_path)
        return ""

    try:
        df = pd.read_csv(file_path, low_memory=False)

        if len(df) > 1000:
            LOGGER.warning("CSV truncated to 1000 rows: %s", file_path)
            df = df.head(1000)

        rows = []
        for _, row in df.iterrows():
            rows.append(
                "ROW | " + " | ".join(
                    f"{col}={str(row[col]).strip()}"
                    for col in df.columns
                    if pd.notna(row[col])
                )
            )

        return _clean_text("\n".join(rows))
    except Exception as e:
        LOGGER.error("CSV parse failed (%s): %s", file_path, e)
        return ""


def parse_docx(file_path: str) -> str:
    try:
        from docx import Document
    except ImportError:
        LOGGER.warning("python-docx not installed; skipping DOCX: %s", file_path)
        return ""

    try:
        doc = Document(file_path)
        parts = []

        for p in doc.paragraphs:
            if p.text.strip():
                parts.append(p.text)

        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip():
                    parts.append(row_text)

        return _clean_text("\n".join(parts))
    except Exception as e:
        LOGGER.error("DOCX parse failed (%s): %s", file_path, e)
        return ""


def parse_pdf(file_path: str) -> str:
    try:
        text = pdf_extract_text(file_path)
        text = _clean_text(text)

        if text:
            return text

        LOGGER.info("PDF appears scanned, attempting LIMITED OCR: %s", file_path)

        from pdf2image import convert_from_path

        MAX_PAGES = 5        # hard safety limit
        DPI = 200            # lower memory footprint
        MAX_CHARS = 20_000   # stop early

        ocr_parts = []

        images = convert_from_path(
            file_path,
            dpi=DPI,
            first_page=1,
            last_page=MAX_PAGES,
        )

        for img in images:
            page_text = pytesseract.image_to_string(img, lang="eng")
            ocr_parts.append(page_text)

            if sum(len(p) for p in ocr_parts) > MAX_CHARS:
                LOGGER.info("OCR char budget reached, stopping early")
                break

        return _clean_text("\n".join(ocr_parts))

    except Exception as e:
        LOGGER.error("PDF OCR failed (%s): %s", file_path, e)
        return ""



# ---------------------------------------------------------------------
# Image OCR
# ---------------------------------------------------------------------

def parse_image(file_path: str) -> str:
    try:
        from PIL import Image
        import pytesseract
    except ImportError:
        LOGGER.warning("OCR deps missing; skipping image: %s", file_path)
        return ""

    try:
        img = Image.open(file_path).convert("L")
        text = pytesseract.image_to_string(
            img,
            lang="eng",
            config="--psm 6",
        )
        return _clean_text(text)
    except Exception as e:
        LOGGER.error("Image OCR failed (%s): %s", file_path, e)
        return ""


# ---------------------------------------------------------------------
# Audio / Video (Whisper)
# ---------------------------------------------------------------------

_WHISPER_MODEL = None
_WHISPER_LOCK = threading.Lock()

def _load_whisper_model():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        with _WHISPER_LOCK:
            if _WHISPER_MODEL is None:
                try:
                    import whisper
                    _WHISPER_MODEL = whisper.load_model("base")
                except Exception as e:
                    LOGGER.warning("Whisper unavailable: %s", e)
                    _WHISPER_MODEL = False
    return _WHISPER_MODEL


def parse_audio(file_path: str) -> str:
    try:
        model = _load_whisper_model()
        if not model:
            return ""
        result = model.transcribe(file_path)
        return _clean_text(result.get("text", ""))
    except Exception as e:
        LOGGER.error("Audio transcription failed (%s): %s", file_path, e)
        return ""


def parse_video(file_path: str) -> str:
    tmp_path = None
    try:
        from moviepy import VideoFileClip
    except ImportError:
        LOGGER.warning("moviepy not installed; skipping video: %s", file_path)
        return ""

    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        clip = VideoFileClip(file_path)
        if clip.audio:
            clip.audio.write_audiofile(tmp_path, logger=None)
        clip.close()

        return parse_audio(tmp_path)

    except Exception as e:
        LOGGER.error("Video parse failed (%s): %s", file_path, e)
        return ""

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
