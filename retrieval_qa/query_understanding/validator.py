"""
Query Validator
---------------

Final validation and consistency gate for Query Understanding.

Responsibilities:
- Validate parsed query, intent, and ambiguity signals
- Detect contradictory or unsafe states
- Normalize confidence and ambiguity behavior
- Produce a single planner-ready signal bundle

This module:
✅ does NOT classify intent
✅ does NOT detect ambiguity
✅ does NOT plan retrieval
❌ must never use LLMs
"""

from __future__ import annotations
from typing import Dict, Any, Optional


class QueryValidator:
    """
    Validates and consolidates query-understanding signals
    before they are consumed by the retrieval planner.
    """

    # -----------------------------
    # Public API
    # -----------------------------

    def validate(
        self,
        parsed: Dict[str, Any],
        intent: Dict[str, Any],
        ambiguity: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate and consolidate signals.

        Returns a planner-ready dict.
        """

        # -----------------------------
        # Basic structural validation
        # -----------------------------
        tokens = parsed.get("tokens", [])
        if not tokens:
            return self._invalid("empty_query")

        intent_label = intent.get("intent", "UNKNOWN")
        intent_conf = float(intent.get("confidence", 0.0))

        is_ambiguous = bool(ambiguity.get("is_ambiguous", False))
        ambiguity_score = float(ambiguity.get("ambiguity_score", 0.0))
        ambiguity_types = ambiguity.get("types", [])

        # -----------------------------
        # Confidence normalization
        # -----------------------------
        # UNKNOWN intent should never have high confidence
        if intent_label == "UNKNOWN" and intent_conf > 0.5:
            intent_conf = 0.5

        # -----------------------------
        # Ambiguity policy
        # -----------------------------
        needs_clarification = False

        if is_ambiguous:
            # procedural & factual ambiguity is dangerous
            if intent_label in {"FACTUAL", "PROCEDURAL", "ANALYTICAL"}:
                needs_clarification = True

        # -----------------------------
        # Source allowances
        # -----------------------------
        filters = parsed.get("filters", {})
        source_hint = filters.get("source")

        allow_local = True
        allow_global = True

        if source_hint == "local":
            allow_global = False
        elif source_hint == "global":
            allow_local = False

        # -----------------------------
        # Risk assessment
        # -----------------------------
        risk_level = self._risk_level(
            intent_label=intent_label,
            intent_conf=intent_conf,
            ambiguity_score=ambiguity_score,
        )

        return {
            "is_valid": True,
            "blocking_reason": None,

            "intent": intent_label,
            "intent_confidence": round(intent_conf, 3),

            "ambiguity": {
                "is_ambiguous": is_ambiguous,
                "score": round(ambiguity_score, 3),
                "types": ambiguity_types,
            },

            "filters": filters,
            "flags": parsed.get("flags", {}),

            "planner_hints": {
                "needs_clarification": needs_clarification,
                "allow_local": allow_local,
                "allow_global": allow_global,
                "risk_level": risk_level,
            },
        }

    # -----------------------------
    # Helpers
    # -----------------------------

    def _invalid(self, reason: str) -> Dict[str, Any]:
        return {
            "is_valid": False,
            "blocking_reason": reason,
        }

    def _risk_level(
        self,
        intent_label: str,
        intent_conf: float,
        ambiguity_score: float,
    ) -> str:
        """
        Compute a conservative risk level for the planner.
        """
        if ambiguity_score >= 0.7:
            return "high"
        if intent_label == "UNKNOWN" or intent_conf < 0.5:
            return "medium"
        return "low"
