"""
Budget Allocator
----------------

Deterministic policy module that allocates retrieval budgets
based on query understanding signals.

This module:
✅ is rule-based
✅ produces hard numeric limits
✅ contains NO retrieval logic
✅ contains NO LLM usage
"""

from __future__ import annotations

from typing import Dict, Any

from retrieval_qa.planning.plan_schema import RetrievalBudget


class BudgetAllocator:
    """
    Allocates retrieval budgets based on query properties.

    Goals:
    - Prevent runaway retrieval
    - Reduce scope for ambiguous queries
    - Increase recall for analytical / exploratory queries
    - Remain deterministic and explainable
    """

    # --------------------------------------------------
    # Public API
    # --------------------------------------------------

    def allocate(self, signals: Dict[str, Any]) -> RetrievalBudget:
        """
        Allocate retrieval budgets from query-understanding signals.

        Expected signals schema:
        {
            "intent": str,
            "is_ambiguous": bool,
            "filters": dict,
            "flags": dict
        }
        """

        intent = signals.get("intent", "UNKNOWN")
        is_ambiguous = bool(signals.get("is_ambiguous", False))
        filters = signals.get("filters", {}) or {}
        flags = signals.get("flags", {}) or {}

        # --------------------------------------------------
        # Base defaults (safe, conservative)
        # --------------------------------------------------

        max_local = 8
        max_global = 4
        max_tokens = 4096
        max_time_s = 15.0
        max_iterations = 2

        # --------------------------------------------------
        # Ambiguity handling (precision > recall)
        # --------------------------------------------------

        if is_ambiguous:
            max_local = min(max_local, 5)
            max_global = min(max_global, 2)
            max_iterations = 1

        # --------------------------------------------------
        # Intent-based adjustments
        # --------------------------------------------------

        if intent == "PERSONAL":
            max_local += 4
            max_global = max(0, max_global - 2)

        elif intent == "FACTUAL":
            max_global += 2

        elif intent == "PROCEDURAL":
            max_global += 3
            max_tokens += 1024

        elif intent == "ANALYTICAL":
            max_local += 2
            max_global += 2
            max_tokens += 1024

        elif intent == "TEMPORAL":
            max_global += 4
            max_local = max(0, max_local - 2)

        elif intent == "NAVIGATIONAL":
            max_local += 2
            max_iterations = 1

        # --------------------------------------------------
        # Source hint adjustments
        # --------------------------------------------------

        source_hint = filters.get("source")

        if source_hint == "local":
            max_local += 3
            max_global = max(0, max_global - 2)

        elif source_hint == "global":
            max_global += 3
            max_local = max(0, max_local - 2)

        # --------------------------------------------------
        # Query shape signals
        # --------------------------------------------------

        if flags.get("is_lookup"):
            max_local = min(max_local, 5)
            max_global = min(max_global, 3)

        if flags.get("is_question"):
            max_tokens += 512

        # --------------------------------------------------
        # Final safety clamps (absolute bounds)
        # --------------------------------------------------

        max_local = max(0, min(max_local, 20))
        max_global = max(0, min(max_global, 10))
        max_tokens = max(1024, min(max_tokens, 8192))
        max_iterations = max(1, min(max_iterations, 3))
        # -------------------------
        # Ambiguity dominance clamp (FINAL)
        # -------------------------
        if is_ambiguous:
            max_local = min(max_local, 5)
            max_global = min(max_global, 2)
            max_iterations = min(max_iterations, 1)

        return RetrievalBudget(
            max_local_docs=max_local,
            max_global_docs=max_global,
            max_tokens=max_tokens,
            max_time_s=max_time_s,
            max_iterations=max_iterations,
        )
