"""
chunker.py
----------
Deterministic chunk execution engine.

This module executes chunking according to a provided
ChunkingStrategy. All decisions are made upstream.

Design constraints:
- deterministic
- strategy-driven
- no semantic logic
- stable chunk hashes
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, Iterable, List

from ingestion.chunking.strategies import ChunkingStrategy


# ---------------------------------------------------------------------
# Token estimation (lightweight, deterministic)
# ---------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """
    Approximate token count using a conservative heuristic.
    """
    if not text:
        return 0
    # ~4 chars per token heuristic
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------

def stable_chunk_hash(text: str) -> str:
    """
    Generate a stable hash for chunk identity.
    """
    normalized = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------
# Chunk execution
# ---------------------------------------------------------------------

def chunk_text(
    *,
    text: str,
    strategy: ChunkingStrategy,
) -> List[Dict[str, object]]:
    """
    Chunk text according to the given strategy.

    Returns:
        List of chunk dicts:
        {
            "chunk_index": int,
            "chunk_text": str,
            "token_count": int,
            "chunk_hash": str,
        }
    """
    mode = strategy["mode"]

    # -------------------------------------------------------------
    # No chunking (ISOLATED or disabled)
    # -------------------------------------------------------------
    if mode == "none" or not text.strip():
        return []

    max_tokens = strategy["max_tokens"]
    overlap_tokens = strategy["overlap_tokens"]

    # -------------------------------------------------------------
    # Select splitting units
    # -------------------------------------------------------------
    if mode == "transcript":
        units = _split_transcript(text)
    elif mode == "code_block":
        units = _split_code_blocks(text)
    elif mode == "table_row":
        units = _split_table_rows(text)
    elif mode == "section":
        units = _split_sections(text)
    else:  # paragraph (default)
        units = _split_paragraphs(text)

    # -------------------------------------------------------------
    # Pack units into token-bounded chunks
    # -------------------------------------------------------------
    chunks: List[Dict[str, object]] = []
    buffer: List[str] = []
    buffer_tokens = 0
    chunk_index = 0

    for unit in units:
        unit = unit.strip()
        if not unit:
            continue

        unit_tokens = estimate_tokens(unit)

        # Force-split very large units
        if unit_tokens > max_tokens:
            forced = _force_split(unit, max_tokens)
            for f in forced:
                chunks.append(_make_chunk(f, chunk_index))
                chunk_index += 1
            buffer = []
            buffer_tokens = 0
            continue

        if buffer_tokens + unit_tokens <= max_tokens:
            buffer.append(unit)
            buffer_tokens += unit_tokens
        else:
            chunks.append(_make_chunk(" ".join(buffer), chunk_index))
            chunk_index += 1

            # overlap handling
            if overlap_tokens > 0:
                buffer = _overlap_tail(buffer, overlap_tokens)
                buffer_tokens = estimate_tokens(" ".join(buffer))
            else:
                buffer = []
                buffer_tokens = 0

            buffer.append(unit)
            buffer_tokens += unit_tokens

    if buffer:
        chunks.append(_make_chunk(" ".join(buffer), chunk_index))

    return chunks


# ---------------------------------------------------------------------
# Splitters (pure, deterministic)
# ---------------------------------------------------------------------

def _split_paragraphs(text: str) -> List[str]:
    return [p for p in re.split(r"\n{2,}", text) if p.strip()]


def _split_sections(text: str) -> List[str]:
    return re.split(r"\n(?=[A-Z][A-Z\s]{3,}$)", text, flags=re.MULTILINE)


def _split_transcript(text: str) -> List[str]:
    return re.split(r"(?<=[.!?])\s+", text)


def _split_code_blocks(text: str) -> List[str]:
    blocks = re.split(r"\n(?=\s*(def |class |function |\{))", text)
    return [b for b in blocks if b.strip()]


def _split_table_rows(text: str) -> List[str]:
    return [line for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _force_split(text: str, max_tokens: int) -> List[str]:
    words = text.split()
    chunks = []
    current = []
    tokens = 0

    for w in words:
        t = estimate_tokens(w)
        if tokens + t > max_tokens:
            chunks.append(" ".join(current))
            current = []
            tokens = 0
        current.append(w)
        tokens += t

    if current:
        chunks.append(" ".join(current))

    return chunks


def _overlap_tail(units: List[str], overlap_tokens: int) -> List[str]:
    tail = []
    tokens = 0

    for unit in reversed(units):
        t = estimate_tokens(unit)
        if tokens + t > overlap_tokens:
            break
        tail.insert(0, unit)
        tokens += t

    return tail


def _make_chunk(text: str, index: int) -> Dict[str, object]:
    token_count = estimate_tokens(text)
    return {
        "chunk_index": index,
        "chunk_text": text,
        "token_count": token_count,
        "chunk_hash": stable_chunk_hash(text),
    }
