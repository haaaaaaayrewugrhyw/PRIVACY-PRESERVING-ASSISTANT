"""
density.py
----------
Statistical density & dominance analysis for ingestion.

This module computes NON-SEMANTIC signals used to:
- detect repetition-heavy content
- estimate information density
- identify dominance risk (e.g. stopwords.txt problem)

Design constraints:
- deterministic
- explainable
- no language models
- no semantic interpretation
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List


# ---------------------------------------------------------------------
# Tokenization (simple, deterministic)
# ---------------------------------------------------------------------

_TOKEN_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """
    Deterministic tokenization.
    Lowercased, word-based.
    """
    if not text:
        return []
    return _TOKEN_PATTERN.findall(text.lower())


# ---------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------

def repetition_ratio(tokens: List[str]) -> float:
    """
    Measures how repetitive the text is.

    Returns:
        ratio in [0, 1]
        0   → all tokens unique
        1   → all tokens identical
    """
    if not tokens:
        return 0.0

    counts = Counter(tokens)
    most_common = counts.most_common(1)[0][1]
    return most_common / len(tokens)


def entropy(tokens: List[str]) -> float:
    """
    Shannon entropy over token distribution.

    Higher entropy → richer information
    Lower entropy  → repetitive / low-value content
    """
    if not tokens:
        return 0.0

    counts = Counter(tokens)
    total = len(tokens)

    ent = 0.0
    for count in counts.values():
        p = count / total
        ent -= p * math.log2(p)

    return ent


def normalized_entropy(tokens: List[str]) -> float:
    """
    Entropy normalized to [0, 1].

    0 → extremely repetitive
    1 → maximally diverse
    """
    if not tokens:
        return 0.0

    unique = len(set(tokens))
    if unique <= 1:
        return 0.0

    max_entropy = math.log2(unique)
    if max_entropy == 0:
        return 0.0

    return entropy(tokens) / max_entropy


# ---------------------------------------------------------------------
# Dominance & density signals
# ---------------------------------------------------------------------

def dominance_score(tokens: List[str]) -> float:
    """
    Estimates retrieval dominance risk.

    High score means:
    - few tokens dominate
    - high chance of overpowering retrieval
    """
    if not tokens:
        return 0.0

    counts = Counter(tokens)
    total = len(tokens)

    # Top-k concentration (k=5)
    top_k = sum(c for _, c in counts.most_common(5))
    return top_k / total


def density_metrics(text: str) -> Dict[str, float]:
    """
    Compute all density-related metrics for a text block.

    Returns a dict of numeric, explainable signals.
    """
    tokens = tokenize(text)

    return {
        "token_count": len(tokens),
        "unique_token_count": len(set(tokens)),
        "repetition_ratio": repetition_ratio(tokens),
        "entropy": entropy(tokens),
        "normalized_entropy": normalized_entropy(tokens),
        "dominance_score": dominance_score(tokens),
    }


# ---------------------------------------------------------------------
# Heuristic flags (NON-DESTRUCTIVE)
# ---------------------------------------------------------------------

def density_flags(metrics: Dict[str, float]) -> Dict[str, bool]:
    """
    Convert numeric metrics into conservative flags.

    These flags NEVER delete or exclude data.
    They are used later for gating decisions.
    """
    return {
        "very_low_entropy": metrics["normalized_entropy"] < 0.25,
        "high_repetition": metrics["repetition_ratio"] > 0.4,
        "high_dominance_risk": metrics["dominance_score"] > 0.5,
        "very_short": metrics["token_count"] < 20,
    }
