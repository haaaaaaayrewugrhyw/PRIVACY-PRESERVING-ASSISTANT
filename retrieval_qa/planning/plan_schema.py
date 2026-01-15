"""
Plan Schema
-----------

Defines immutable, explainable data structures used by the Retrieval Planner.

This module:
✅ contains NO decision logic
✅ contains NO retrieval code
✅ contains NO LLM usage
✅ is purely structural and serializable

The planner produces these objects.
The orchestrator executes them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


# ============================================================
# Enumerations (runtime-safe, test-safe)
# ============================================================

class RetrievalSource(str, Enum):
    """
    Where evidence is retrieved from.
    """
    LOCAL = "local"
    GLOBAL = "global"


class RetrievalMode(str, Enum):
    """
    How retrieval is performed.
    """
    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


class ExecutionStage(str, Enum):
    """
    Pipeline execution stages.
    """
    LOCAL_RETRIEVAL = "local_retrieval"
    GLOBAL_RETRIEVAL = "global_retrieval"
    FUSION = "fusion"
    REASONING = "reasoning"
    REFINEMENT = "refinement"


# ============================================================
# Budget definition
# ============================================================

@dataclass(frozen=True)
class RetrievalBudget:
    """
    Hard limits for retrieval execution.
    """

    max_local_docs: int = 10
    max_global_docs: int = 5
    max_tokens: int = 4096
    max_time_s: float = 15.0
    max_iterations: int = 2


# ============================================================
# Retrieval step (planner-level abstraction)
# ============================================================

@dataclass(frozen=True)
class RetrievalStep:
    """
    A single retrieval action in the execution plan.

    NOTE:
    - `max_docs` is a planner-level limit
    - Retrieval modules decide how to honor it
    """

    stage: ExecutionStage
    source: RetrievalSource
    mode: RetrievalMode = RetrievalMode.SEMANTIC

    max_docs: int = 5
    filters: Dict[str, Optional[str]] = field(default_factory=dict)

    required: bool = True
    description: Optional[str] = None


# ============================================================
# Evidence policy
# ============================================================

@dataclass(frozen=True)
class EvidencePolicy:
    """
    Controls evidence merging and validation.
    """

    min_sources: int = 1
    diversity_required: bool = True
    provenance_required: bool = True
    confidence_threshold: float = 0.5


# ============================================================
# Refinement policy
# ============================================================

@dataclass(frozen=True)
class RefinementPolicy:
    """
    Controls self-evaluation and refinement loops.
    """

    enabled: bool = True
    max_loops: int = 1
    stop_on_confidence: float = 0.85
    allow_query_rewrite: bool = True


# ============================================================
# Full retrieval plan
# ============================================================

@dataclass(frozen=True)
class RetrievalPlan:
    """
    Complete execution plan produced by RetrievalPlanner.

    This object is the SINGLE source of truth
    for downstream execution.
    """

    intent: str
    is_ambiguous: bool

    steps: List[RetrievalStep]

    budgets: RetrievalBudget
    evidence_policy: EvidencePolicy
    refinement_policy: RefinementPolicy

    reasoning_required: bool = True
    metadata: Dict[str, str] = field(default_factory=dict)

    # --------------------------------------------------------
    # Read-only helpers
    # --------------------------------------------------------

    def uses_local(self) -> bool:
        return any(step.source == RetrievalSource.LOCAL for step in self.steps)

    def uses_global(self) -> bool:
        return any(step.source == RetrievalSource.GLOBAL for step in self.steps)

    def max_documents(self) -> int:
        return sum(step.max_docs for step in self.steps)

    def to_dict(self) -> Dict:
        """
        Serialize plan for logging, debugging, or tests.
        Enums are converted to string values.
        """
        return {
            "intent": self.intent,
            "is_ambiguous": self.is_ambiguous,
            "steps": [
                {
                    **step.__dict__,
                    "stage": step.stage.value,
                    "source": step.source.value,
                    "mode": step.mode.value,
                }
                for step in self.steps
            ],
            "budgets": self.budgets.__dict__,
            "evidence_policy": self.evidence_policy.__dict__,
            "refinement_policy": self.refinement_policy.__dict__,
            "reasoning_required": self.reasoning_required,
            "metadata": self.metadata,
        }
