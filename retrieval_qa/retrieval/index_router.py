from __future__ import annotations

from typing import Dict, List
import math
import re

import faiss
from retrieval_qa.utils.logger import get_logger

LOGGER = get_logger("retrieval.index_router")


class IndexRouter:
    """
    Intelligent, generic, user-agnostic index router.

    Uses:
    - Query intent signals
    - Index size statistics (FAISS ntotal)
    - Deterministic budget allocation

    Makes NO assumptions about index semantics.
    """

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def route(
        self,
        query: str,
        faiss_indexes: Dict[str, faiss.Index],
        total_budget: int,
    ) -> Dict[str, int]:
        """
        Decide how many results to pull from each index.

        Args:
            query: user query
            faiss_indexes: {index_name: faiss.Index}
            total_budget: total retrieval slots

        Returns:
            Dict[index_name, top_k]
        """
        if not query or not faiss_indexes or total_budget <= 0:
            return {}

        signals = self._analyze_query(query)
        index_stats = self._analyze_indexes(faiss_indexes)

        weights = self._assign_weights(
            signals=signals,
            index_stats=index_stats,
        )

        plan = self._allocate_budget(weights, total_budget)

        LOGGER.info("Index routing plan: %s", plan)
        return plan

    # ---------------------------------------------------------
    # Query analysis
    # ---------------------------------------------------------

    def _analyze_query(self, query: str) -> Dict[str, bool]:
        q = query.lower().strip()
        tokens = q.split()

        return {
            "is_short": len(tokens) <= 2,
            "is_question": q.endswith("?") or q.startswith(("what", "why", "how")),
            "is_lookup": bool(re.search(r"\b(show|open|find|get|list)\b", q)),
            "is_explanatory": bool(re.search(r"\b(explain|overview|summary|architecture|how)\b", q)),
            "is_nonsense": len(tokens) == 1 and not tokens[0].isalpha(),
        }

    # ---------------------------------------------------------
    # Index statistics analysis (GENERIC)
    # ---------------------------------------------------------

    def _analyze_indexes(
        self,
        faiss_indexes: Dict[str, faiss.Index],
    ) -> Dict[str, Dict[str, float]]:
        """
        Extract generic statistics from FAISS indexes.
        """
        stats = {}
        for name, index in faiss_indexes.items():
            stats[name] = {
                "size": index.ntotal,
                "log_size": math.log(index.ntotal + 1),
            }
        return stats

    # ---------------------------------------------------------
    # Weight assignment
    # ---------------------------------------------------------

    def _assign_weights(
        self,
        signals: Dict[str, bool],
        index_stats: Dict[str, Dict[str, float]],
    ) -> Dict[str, float]:
        """
        Compute per-index weight using query + index signals.
        """
        weights: Dict[str, float] = {}

        max_log_size = max(s["log_size"] for s in index_stats.values())

        for idx, stats in index_stats.items():
            w = 1.0

            # ---- Index size bias ----
            # Smaller indexes → precision
            # Larger indexes → recall
            size_ratio = stats["log_size"] / max_log_size
            w *= (1.2 - size_ratio)

            # ---- Query-driven modulation ----
            if signals["is_lookup"]:
                w *= 1.3  # precision boost

            if signals["is_short"]:
                w *= 1.2  # recall boost

            if signals["is_explanatory"]:
                w *= 0.9  # prevent domination

            if signals["is_nonsense"]:
                w *= 1.0  # neutral

            weights[idx] = max(w, 0.1)

        return weights

    # ---------------------------------------------------------
    # Budget allocation
    # ---------------------------------------------------------

    def _allocate_budget(
        self,
        weights: Dict[str, float],
        total_budget: int,
    ) -> Dict[str, int]:
        total_weight = sum(weights.values())
        if total_weight == 0:
            return {}

        allocations = {
            idx: max(1, int((w / total_weight) * total_budget))
            for idx, w in weights.items()
        }

        # Fix rounding deterministically
        diff = total_budget - sum(allocations.values())
        ordered = sorted(weights.keys(), key=lambda k: weights[k], reverse=True)

        i = 0
        while diff != 0:
            allocations[ordered[i % len(ordered)]] += 1 if diff > 0 else -1
            diff += -1 if diff > 0 else 1
            i += 1

        return {k: v for k, v in allocations.items() if v > 0}
