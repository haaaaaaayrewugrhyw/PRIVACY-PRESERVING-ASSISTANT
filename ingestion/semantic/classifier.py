"""
classifier.py
-------------
Rule-based structural & modality classification (NON-SEMANTIC).

This module assigns SOFT labels describing what a piece of content
*looks like* structurally.

Design constraints:
- deterministic
- explainable
- no semantic interpretation
- no ingestion decisions
"""

from __future__ import annotations

from typing import Dict, List


# ---------------------------------------------------------------------
# Thresholds (conservative defaults)
# ---------------------------------------------------------------------

CODE_SYMBOL_RATIO_THRESHOLD = 0.015
OCR_NOISE_RATIO_THRESHOLD = 0.15
TIMESTAMP_RATIO_THRESHOLD = 0.01
LIST_RATIO_THRESHOLD = 0.25
TABLE_RATIO_THRESHOLD = 0.15


# ---------------------------------------------------------------------
# Classification logic
# ---------------------------------------------------------------------

def classify_text_signals(
    *,
    density: Dict[str, float],
    density_flags: Dict[str, bool],
    structure: Dict[str, float],
    noise: Dict[str, float],
) -> List[str]:
    """
    Classify text into SOFT structural categories.

    Returns:
        List of labels (may be empty or multiple).
    """
    labels: List[str] = []

    # --- Code-like ---
    if noise["code_symbol_ratio"] > CODE_SYMBOL_RATIO_THRESHOLD:
        labels.append("code_like")

    # --- OCR / scanned document ---
    if noise["ocr_noise_ratio"] > OCR_NOISE_RATIO_THRESHOLD:
        labels.append("ocr_noisy")

    # --- Transcript / spoken content ---
    if noise["timestamp_ratio"] > TIMESTAMP_RATIO_THRESHOLD:
        labels.append("transcript_like")

    # --- List-heavy content ---
    if structure["list_line_ratio"] > LIST_RATIO_THRESHOLD:
        labels.append("list_like")

    # --- Table-heavy content ---
    if structure["table_line_ratio"] > TABLE_RATIO_THRESHOLD:
        labels.append("table_like")

    # --- Extremely repetitive / reference-like ---
    if density_flags.get("very_low_entropy") and density_flags.get("high_repetition"):
        labels.append("reference_like")

    # --- Very short / metadata-like ---
    if density_flags.get("very_short"):
        labels.append("very_short")

    return labels


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def classify_analysis(analysis: Dict[str, object]) -> Dict[str, object]:
    """
    Produce a classification summary from analyzer output.

    Input:
        analysis = output of semantic.analyzer.analyze_text()

    Output:
        {
            "labels": [...],
            "confidence": "low" | "medium"
        }
    """
    labels = classify_text_signals(
        density=analysis["density"],
        density_flags=analysis["density_flags"],
        structure=analysis["structure"],
        noise=analysis["noise"],
    )

    # Confidence is deliberately coarse
    confidence = "medium" if len(labels) >= 2 else "low"

    return {
        "labels": labels,
        "confidence": confidence,
    }
