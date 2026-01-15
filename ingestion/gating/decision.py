"""
decision.py
-----------
Retrieval gating & isolation decisions for ingestion.

This module assigns retrieval tiers based on:
- statistical density signals
- structural analysis
- soft classification labels

Design constraints:
- conservative
- deterministic
- non-destructive
- no semantic interpretation
"""

from __future__ import annotations

from typing import Dict, Literal


# ---------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------

GatingTier = Literal["PRIMARY", "SECONDARY", "ISOLATED"]


# ---------------------------------------------------------------------
# Core gating logic
# ---------------------------------------------------------------------

def decide_gating_tier(
    *,
    analysis: Dict[str, object],
    classification: Dict[str, object],
) -> GatingTier:
    """
    Decide retrieval tier for a representation.

    Input:
        analysis      → output of semantic.analyzer.analyze_text()
        classification→ output of semantic.classifier.classify_analysis()

    Output:
        GatingTier
    """
    density_flags = analysis["density_flags"]
    noise = analysis["noise"]
    labels = classification["labels"]

    # -------------------------------------------------------------
    # ISOLATED: high-risk for dominance or noise
    # -------------------------------------------------------------
    if (
        density_flags.get("high_dominance_risk")
        or density_flags.get("very_low_entropy")
        or "ocr_noisy" in labels
    ):
        return "ISOLATED"

    # -------------------------------------------------------------
    # SECONDARY: useful but not ideal for primary retrieval
    # -------------------------------------------------------------
    if (
        "reference_like" in labels
        or "very_short" in labels
        or "table_like" in labels
        or "list_like" in labels
        or noise["timestamp_ratio"] > 0
    ):
        return "SECONDARY"

    # -------------------------------------------------------------
    # PRIMARY: safe default
    # -------------------------------------------------------------
    return "PRIMARY"


# ---------------------------------------------------------------------
# Explanation helper (for debugging & audit)
# ---------------------------------------------------------------------

def explain_gating_decision(
    *,
    analysis: Dict[str, object],
    classification: Dict[str, object],
    tier: GatingTier,
) -> Dict[str, object]:
    """
    Produce an explainable summary of why a tier was chosen.
    """
    return {
        "tier": tier,
        "density_flags": analysis["density_flags"],
        "labels": classification["labels"],
        "noise": analysis["noise"],
    }
