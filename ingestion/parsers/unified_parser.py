"""
unified_parser.py
-----------------
Unified text extraction dispatcher for ingestion.

Responsibilities:
- Route files to correct low-level parser
- Perform basic quality checks
- Return clean text or empty string

Design goals:
- Single entry point for parsing
- Safe failure behavior
- No ingestion decisions
- No chunking / embedding logic
"""

from __future__ import annotations

import os
from typing import Callable, Dict

from ingestion.parsers.file_parsers import (
    parse_txt,
    parse_csv,
    parse_docx,
    parse_pdf,
    parse_image,
    parse_audio,
    parse_video,
)
from ingestion.logs.logger import get_logger

LOGGER = get_logger("ingestion.parsers.unified")


# ---------------------------------------------------------------------
# Parser registry
# ---------------------------------------------------------------------

_PARSERS: Dict[str, Callable[[str], str]] = {
    ".txt": parse_txt,
    ".csv": parse_csv,
    ".docx": parse_docx,
    ".pdf": parse_pdf,
    ".png": parse_image,
    ".jpg": parse_image,
    ".jpeg": parse_image,
    ".tiff": parse_image,
    ".mp3": parse_audio,
    ".wav": parse_audio,
    ".mp4": parse_video,
    ".mov": parse_video,
    ".mkv": parse_video,
}


# ---------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------

def _is_low_quality(text: str, ext: str) -> bool:
    """
    Conservative quality filter to avoid indexing garbage.
    """
    if not text:
        return True

    words = text.split()
    if not words:
        return True

    min_words = 5 if ext in {".txt", ".csv"} else 8
    if len(words) < min_words:
        return True

    unique_ratio = len(set(words)) / max(len(words), 1)
    min_ratio = (
        0.08 if ext == ".pdf"
        else 0.10 if ext in {".csv", ".docx"}
        else 0.15
    )

    return unique_ratio < min_ratio


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def extract_text(file_path: str) -> str:
    """
    Extract clean text from a file.

    Returns:
        Cleaned text string or empty string.
    """
    if not os.path.exists(file_path):
        LOGGER.warning("File not found: %s", file_path)
        return ""

    ext = os.path.splitext(file_path)[1].lower()
    parser = _PARSERS.get(ext)

    if not parser:
        LOGGER.warning("Unsupported file type: %s", file_path)
        return ""

    try:
        text = parser(file_path)
        if not isinstance(text, str):
            return ""

        text = text.strip()

        # Media transcripts are exempt from lexical quality filters
        if ext not in {".mp3", ".wav", ".mp4", ".mov", ".mkv", ".m4a", ".aac"}:
            if _is_low_quality(text, ext):
                LOGGER.warning("Low-quality extraction skipped: %s", file_path)
                return ""

        LOGGER.debug(
            "Extracted %d characters from %s",
            len(text),
            os.path.basename(file_path),
        )
        return text

    except Exception as e:
        LOGGER.error(
            "Unified parse failed [%s] (%s): %s",
            parser.__name__,
            file_path,
            e,
        )
        return ""
