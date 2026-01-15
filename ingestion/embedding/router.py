"""
router.py
---------
Embedding routing & eligibility logic.

This module decides:
- whether a chunk should be embedded
- which logical embedding index to use
- what representation role it plays

Design constraints:
- deterministic
- conservative
- privacy-first
- no model calls
"""

from __future__ import annotations

from typing import Dict, Literal, TypedDict


# ---------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------

EmbeddingRole = Literal[
    "semantic",      # normal semantic retrieval
    "reference",     # low-priority / fallback
    "none",          # not embedded
]


class EmbeddingRoute(TypedDict):
    embed: bool
    role: EmbeddingRole
    index_name: str


# ---------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------

def route_embedding(
    *,
    modality: str,
    gating_tier: str,
    classification: Dict[str, object],
) -> EmbeddingRoute:
    """
    Decide embedding routing for a chunk.

    Input:
        modality        → text | image | video | audio | code | etc.
        gating_tier     → PRIMARY | SECONDARY | ISOLATED
        classification  → output of semantic.classifier

    Output:
        EmbeddingRoute
    """

    labels = classification.get("labels", [])

    # -------------------------------------------------------------
    # ISOLATED: never embedded
    # -------------------------------------------------------------
    if gating_tier == "ISOLATED":
        return {
            "embed": False,
            "role": "none",
            "index_name": "",
        }

    # -------------------------------------------------------------
    # SECONDARY: embed cautiously
    # -------------------------------------------------------------
    if gating_tier == "SECONDARY":
        return {
            "embed": True,
            "role": "reference",
            "index_name": "secondary",
        }

    # -------------------------------------------------------------
    # PRIMARY routing by modality
    # -------------------------------------------------------------
    if modality in {"image", "video", "audio"}:
        # Media embeddings represent *aboutness*, not raw content
        return {
            "embed": True,
            "role": "semantic",
            "index_name": "media",
        }

    if modality == "code" or "code_like" in labels:
        return {
            "embed": True,
            "role": "semantic",
            "index_name": "code",
        }

    # -------------------------------------------------------------
    # Default: textual documents
    # -------------------------------------------------------------
    return {
        "embed": True,
        "role": "semantic",
        "index_name": "text",
    }


# ---------------------------------------------------------------------
# Audit helper
# ---------------------------------------------------------------------

def explain_embedding_route(
    *,
    modality: str,
    gating_tier: str,
    classification: Dict[str, object],
    route: EmbeddingRoute,
) -> Dict[str, object]:
    """
    Explain why a routing decision was made.
    """
    return {
        "modality": modality,
        "gating_tier": gating_tier,
        "labels": classification.get("labels", []),
        "decision": route,
    }
