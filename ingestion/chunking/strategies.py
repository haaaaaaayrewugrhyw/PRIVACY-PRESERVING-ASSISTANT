"""
strategies.py
-------------
Chunking strategy selection (MODALITY-AWARE, NON-SEMANTIC).

This module determines HOW content should be chunked,
but does NOT perform chunking itself.

Design constraints:
- deterministic
- modality-aware
- conservative
- no semantic interpretation
"""

from __future__ import annotations

from typing import Dict, Literal, TypedDict


# ---------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------

ChunkingMode = Literal[
    "none",
    "paragraph",
    "section",
    "transcript",
    "table_row",
    "code_block",
]


class ChunkingStrategy(TypedDict):
    mode: ChunkingMode
    max_tokens: int
    overlap_tokens: int


# ---------------------------------------------------------------------
# Strategy decision logic
# ---------------------------------------------------------------------

def decide_chunking_strategy(
    *,
    modality: str,
    gating_tier: str,
    classification: Dict[str, object],
) -> ChunkingStrategy:
    """
    Decide chunking strategy based on modality and risk.

    Input:
        modality        → high-level modality (text, image, video, code, etc.)
        gating_tier     → PRIMARY / SECONDARY / ISOLATED
        classification  → output of semantic.classifier

    Output:
        ChunkingStrategy
    """

    labels = classification.get("labels", [])

    # -------------------------------------------------------------
    # ISOLATED content: never chunked
    # -------------------------------------------------------------
    if gating_tier == "ISOLATED":
        return {
            "mode": "none",
            "max_tokens": 0,
            "overlap_tokens": 0,
        }

    # -------------------------------------------------------------
    # Media transcripts
    # -------------------------------------------------------------
    if modality in {"audio", "video"} or "transcript_like" in labels:
        return {
            "mode": "transcript",
            "max_tokens": 300,
            "overlap_tokens": 40,
        }

    # -------------------------------------------------------------
    # Code
    # -------------------------------------------------------------
    if modality == "code" or "code_like" in labels:
        return {
            "mode": "code_block",
            "max_tokens": 250,
            "overlap_tokens": 30,
        }

    # -------------------------------------------------------------
    # Tables
    # -------------------------------------------------------------
    if "table_like" in labels:
        return {
            "mode": "table_row",
            "max_tokens": 200,
            "overlap_tokens": 0,
        }

    # -------------------------------------------------------------
    # Structured lists
    # -------------------------------------------------------------
    if "list_like" in labels:
        return {
            "mode": "paragraph",
            "max_tokens": 250,
            "overlap_tokens": 20,
        }

    # -------------------------------------------------------------
    # Default: general text documents
    # -------------------------------------------------------------
    return {
        "mode": "paragraph",
        "max_tokens": 300,
        "overlap_tokens": 40,
    }
