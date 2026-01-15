"""
summarizer.py
-------------
Deterministic, privacy-safe summarization for ingestion.

Responsibilities:
- Produce a short, stable abstract of content
- Work across arbitrary user data (general-purpose)
- Prefer precision over creativity
- Be cheap enough to run on every file

Design principles:
- Local-only (no ML, no cloud)
- Deterministic output
- Conservative: summaries should NOT hallucinate
- Stable across re-ingestion (same input → same output)

This module does NOT:
- Perform semantic analysis (classifier does that)
- Make ingestion decisions
- Generate user-facing answers
"""

from __future__ import annotations

import re
from typing import List, Optional


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_MAX_SENTENCES = 3
DEFAULT_MAX_CHARS = 400


# ---------------------------------------------------------------------
# Sentence splitting (robust, language-agnostic-ish)
# ---------------------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+|\n{2,}"
)


def _split_sentences(text: str) -> List[str]:
    if not text:
        return []
    parts = _SENTENCE_SPLIT_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------
# Scoring heuristics
# ---------------------------------------------------------------------

def _sentence_score(sentence: str) -> float:
    """
    Heuristic score for sentence importance.

    Signals:
    - length (not too short, not too long)
    - presence of numbers (facts)
    - presence of keywords (definitions, summaries)
    """
    s = sentence.strip()
    if not s:
        return 0.0

    length = len(s)

    # Penalize extremely short or extremely long sentences
    if length < 30:
        base = 0.2
    elif length > 300:
        base = 0.3
    else:
        base = 1.0

    score = base

    # Factual bias
    if any(ch.isdigit() for ch in s):
        score += 0.2

    # Definition / summary cues
    lowered = s.lower()
    if any(k in lowered for k in ["this document", "this file", "overview", "summary", "introduction"]):
        score += 0.3

    return score


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def summarize_text(
    text: str,
    *,
    max_sentences: int = DEFAULT_MAX_SENTENCES,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> Optional[str]:
    """
    Generate a short, deterministic summary.

    Parameters
    ----------
    text : str
        Input text
    max_sentences : int
        Maximum number of sentences
    max_chars : int
        Hard character limit

    Returns
    -------
    Optional[str]
        Summary text or None if summarization is not meaningful
    """

    if not text:
        return None

    sentences = _split_sentences(text)

    # Not enough signal to summarize
    if len(sentences) < 2:
        return None

    # Score sentences
    scored = [
        (i, _sentence_score(s), s)
        for i, s in enumerate(sentences)
    ]

    # Sort by score desc, then original order asc (stability)
    scored.sort(key=lambda x: (-x[1], x[0]))

    selected: List[str] = []
    total_chars = 0

    for _, _, sentence in scored:
        if len(selected) >= max_sentences:
            break

        if total_chars + len(sentence) > max_chars:
            continue

        selected.append(sentence)
        total_chars += len(sentence)

    if not selected:
        return None

    # Restore original order for readability
    selected.sort(key=lambda s: sentences.index(s))

    summary = " ".join(selected).strip()

    if not summary:
        return None

    return summary
