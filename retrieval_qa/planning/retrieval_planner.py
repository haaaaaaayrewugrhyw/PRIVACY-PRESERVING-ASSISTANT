"""
Retrieval Planner (CORE BRAIN)
-----------------------------

Converts Query Understanding signals into a deterministic,
explainable RetrievalPlan.

Responsibilities:
- Decide local vs global retrieval
- Select retrieval stages and modes
- Respect hard budgets
- Produce an immutable execution plan

Non-responsibilities:
- No retrieval execution
- No LLM calls
- No embedding logic
"""

from __future__ import annotations

from typing import Dict, Any, List

from retrieval_qa.planning.plan_schema import (
    RetrievalPlan,
    RetrievalStep,
    RetrievalBudget,
    RetrievalSource,
    RetrievalMode,
    ExecutionStage,
    EvidencePolicy,
    RefinementPolicy,
)
from retrieval_qa.planning.budget_allocator import BudgetAllocator


class RetrievalPlanner:
    """
    Deterministic retrieval planner.

    This class represents the system's *planning brain*.
    """

    def __init__(self) -> None:
        self._budget_allocator = BudgetAllocator()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_plan(self, signals: Dict[str, Any]) -> RetrievalPlan:
        """
        Build a retrieval plan from query understanding signals.

        Expected signals schema:
        {
            "intent": str,
            "confidence": float,
            "is_ambiguous": bool,
            "filters": dict,
            "flags": dict
        }
        """

        intent: str = signals.get("intent", "UNKNOWN")
        is_ambiguous: bool = bool(signals.get("is_ambiguous", False))
        filters: Dict[str, Any] = signals.get("filters", {}) or {}
        filters = {
    "source": filters.get("source"),
    "doc_type": filters.get("doc_type"),
    "file_type": filters.get("file_type"),
}

        # --------------------------------------------------
        # Step 1: Allocate hard budgets
        # --------------------------------------------------
        budget: RetrievalBudget = self._budget_allocator.allocate(signals)

        steps: List[RetrievalStep] = []

        # --------------------------------------------------
        # Step 2: Decide LOCAL retrieval
        # --------------------------------------------------
        if self._should_use_local(intent, filters) and budget.max_local_docs > 0:
            steps.append(
                RetrievalStep(
                    stage=ExecutionStage.LOCAL_RETRIEVAL,
                    source=RetrievalSource.LOCAL,
                    mode=RetrievalMode.SEMANTIC,
                    max_docs=budget.max_local_docs,
                    filters=filters,
                    required=True,
                    description="Primary local knowledge retrieval",
                )
            )

        # --------------------------------------------------
        # Step 3: Decide GLOBAL retrieval
        # --------------------------------------------------
        if self._should_use_global(intent, filters, is_ambiguous) and budget.max_global_docs > 0:
            steps.append(
                RetrievalStep(
                    stage=ExecutionStage.GLOBAL_RETRIEVAL,
                    source=RetrievalSource.GLOBAL,
                    mode=RetrievalMode.SEMANTIC,
                    max_docs=budget.max_global_docs,
                    filters=filters,
                    required=not bool(steps),  # optional if local already exists
                    description="Supplemental global knowledge retrieval",
                )
            )

        # --------------------------------------------------
        # Step 4: Safety fallback (never empty)
        # --------------------------------------------------
        if not steps:
            steps.append(
                RetrievalStep(
                    stage=ExecutionStage.LOCAL_RETRIEVAL,
                    source=RetrievalSource.LOCAL,
                    mode=RetrievalMode.SEMANTIC,
                    max_docs=min(3, budget.max_local_docs or 3),
                    filters=filters,
                    required=True,
                    description="Fallback minimal local retrieval",
                )
            )

        # --------------------------------------------------
        # Step 5: Assemble immutable plan
        # --------------------------------------------------
        return RetrievalPlan(
            intent=intent,
            is_ambiguous=is_ambiguous,
            steps=steps,
            budgets=budget,
            evidence_policy=EvidencePolicy(),
            refinement_policy=RefinementPolicy(),
            reasoning_required=True,
            metadata={
                "planner": "rule_based_v1",
                "intent": intent,
            },
        )

    # ------------------------------------------------------------------
    # Decision helpers (PURE LOGIC)
    # ------------------------------------------------------------------

    def _should_use_local(self, intent: str, filters: Dict[str, Any]) -> bool:
        """
        Decide if local knowledge base should be queried.
        """
        if intent in {"PERSONAL", "NAVIGATIONAL", "ANALYTICAL"}:
            return True

        if filters.get("source") == "local":
            return True

        return False


    def _should_use_global(
        self,
        intent: str,
        filters: Dict[str, Any],
        is_ambiguous: bool,
    ) -> bool:
        """
        Decide whether global knowledge is required.
        """
        if filters.get("source") == "global":
            return True

        if intent in {"FACTUAL", "PROCEDURAL", "TEMPORAL"}:
            return True

        if intent == "ANALYTICAL" and not is_ambiguous:
            return True

        return False
