"""
analyzer.py
-----------
Structural & statistical content analysis (NON-SEMANTIC).

This module computes explainable signals about:
- structure (paragraphs, lists, tables)
- noise (OCR artifacts, symbol clutter)
- modality hints (code-like, transcript-like)
- dominance & risk indicators

Design constraints:
- deterministic
- privacy-safe
- no semantic interpretation
- no ingestion decisions
"""

from __future__ import annotations

import re
from typing import Dict

from ingestion.semantic.density import density_metrics, density_flags


# ---------------------------------------------------------------------
# Regex patterns (purely structural)
# ---------------------------------------------------------------------

_CODE_SYMBOL_PATTERN = re.compile(r"[{}();<>]")
_LIST_BULLET_PATTERN = re.compile(r"^\s*([-*•]|\d+\.)\s+", re.MULTILINE)
_TABLE_DELIM_PATTERN = re.compile(r"\|.+\|")
_TIMESTAMP_PATTERN = re.compile(r"\b\d{1,2}:\d{2}\b")
_OCR_NOISE_PATTERN = re.compile(r"(?:\b[a-zA-Z]\b\s*){6,}")
_NON_ALPHA_PATTERN = re.compile(r"[^a-zA-Z\s]")


# ---------------------------------------------------------------------
# Structural metrics
# ---------------------------------------------------------------------

def structural_metrics(text: str) -> Dict[str, float]:
    """
    Compute structural statistics of text.

    These describe *form*, not *meaning*.
    """
    if not text:
        return {
            "line_count": 0,
            "avg_line_length": 0.0,
            "paragraph_count": 0,
            "list_line_ratio": 0.0,
            "table_line_ratio": 0.0,
        }

    lines = text.splitlines()
    non_empty_lines = [l for l in lines if l.strip()]

    line_count = len(non_empty_lines)
    avg_line_length = (
        sum(len(l) for l in non_empty_lines) / line_count
        if line_count > 0 else 0.0
    )

    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    paragraph_count = len(paragraphs)

    list_lines = sum(
        1 for l in non_empty_lines if _LIST_BULLET_PATTERN.search(l)
    )
    table_lines = sum(
        1 for l in non_empty_lines if _TABLE_DELIM_PATTERN.search(l)
    )

    return {
        "line_count": line_count,
        "avg_line_length": avg_line_length,
        "paragraph_count": paragraph_count,
        "list_line_ratio": (
            list_lines / line_count if line_count else 0.0
        ),
        "table_line_ratio": (
            table_lines / line_count if line_count else 0.0
        ),
    }


# ---------------------------------------------------------------------
# Noise & modality hints (still NON-SEMANTIC)
# ---------------------------------------------------------------------

def noise_and_form_metrics(text: str) -> Dict[str, float]:
    """
    Estimate noise levels and form hints.

    Examples:
    - OCR garbage
    - code-heavy text
    - transcript-like patterns
    """
    if not text:
        return {
            "code_symbol_ratio": 0.0,
            "non_alpha_ratio": 0.0,
            "ocr_noise_ratio": 0.0,
            "timestamp_ratio": 0.0,
        }

    length = max(len(text), 1)

    code_symbols = len(_CODE_SYMBOL_PATTERN.findall(text))
    non_alpha = len(_NON_ALPHA_PATTERN.findall(text))
    ocr_noise = len(_OCR_NOISE_PATTERN.findall(text))
    timestamps = len(_TIMESTAMP_PATTERN.findall(text))

    return {
        "code_symbol_ratio": code_symbols / length,
        "non_alpha_ratio": non_alpha / length,
        "ocr_noise_ratio": ocr_noise / max(len(text.split()), 1),
        "timestamp_ratio": timestamps / max(len(text.split()), 1),
    }


# ---------------------------------------------------------------------
# Unified analysis API
# ---------------------------------------------------------------------

def analyze_text(text: str) -> Dict[str, object]:
    """
    Perform full NON-SEMANTIC analysis of text.

    Returns:
        A dict of numeric metrics and boolean flags.
        This output feeds gating & embedding decisions.
    """
    density = density_metrics(text)
    density_flag_set = density_flags(density)

    structure = structural_metrics(text)
    noise = noise_and_form_metrics(text)

    return {
        "density": density,
        "density_flags": density_flag_set,
        "structure": structure,
        "noise": noise,
    }
