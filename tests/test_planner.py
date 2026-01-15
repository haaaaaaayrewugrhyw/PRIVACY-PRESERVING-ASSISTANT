"""
Test suite for Retrieval Planner.

Covers:
- Budget allocation correctness
- Local vs global planning decisions
- Ambiguity handling
- Safety fallback behavior
- Determinism

Design principles:
- No external services
- No LLM dependency
- Rule-based expectations
- Explainable assertions
"""

from retrieval_qa.planning.retrieval_planner import RetrievalPlanner
from retrieval_qa.planning.plan_schema import (
    RetrievalSource,
    ExecutionStage,
)


# -------------------------------------------------------------------
# Helper
# -------------------------------------------------------------------

def run_plan(signals: dict):
    planner = RetrievalPlanner()
    return planner.build_plan(signals)


# -------------------------------------------------------------------
# Core planner behavior tests
# -------------------------------------------------------------------

def test_personal_query_local_only():
    signals = {
        "intent": "PERSONAL",
        "confidence": 0.9,
        "is_ambiguous": False,
        "filters": {},
        "flags": {},
    }

    plan = run_plan(signals)

    assert plan.intent == "PERSONAL"
    assert plan.uses_local() is True
    assert plan.uses_global() is False

    assert plan.steps[0].source == RetrievalSource.LOCAL
    assert plan.steps[0].stage == ExecutionStage.LOCAL_RETRIEVAL
    assert plan.steps[0].max_docs > 0


def test_factual_query_global_required():
    signals = {
        "intent": "FACTUAL",
        "confidence": 0.8,
        "is_ambiguous": False,
        "filters": {},
        "flags": {},
    }

    plan = run_plan(signals)

    assert plan.uses_global() is True
    assert any(step.source == RetrievalSource.GLOBAL for step in plan.steps)


def test_mixed_local_and_global_query():
    signals = {
        "intent": "ANALYTICAL",
        "confidence": 0.7,
        "is_ambiguous": False,
        "filters": {},
        "flags": {},
    }

    plan = run_plan(signals)

    assert plan.uses_local() is True
    assert plan.uses_global() is True
    assert len(plan.steps) == 2


def test_ambiguous_query_reduces_scope():
    signals = {
        "intent": "FACTUAL",
        "confidence": 0.4,
        "is_ambiguous": True,
        "filters": {},
        "flags": {},
    }

    plan = run_plan(signals)

    # Budgets should be conservative
    assert plan.budgets.max_iterations == 1
    assert plan.budgets.max_local_docs <= 5
    assert plan.budgets.max_global_docs <= 2


def test_source_hint_local_only():
    signals = {
        "intent": "UNKNOWN",
        "confidence": 0.5,
        "is_ambiguous": False,
        "filters": {"source": "local"},
        "flags": {},
    }

    plan = run_plan(signals)

    assert plan.uses_local() is True
    assert plan.uses_global() is False


def test_source_hint_global_only():
    signals = {
        "intent": "UNKNOWN",
        "confidence": 0.5,
        "is_ambiguous": False,
        "filters": {"source": "global"},
        "flags": {},
    }

    plan = run_plan(signals)

    assert plan.uses_global() is True


def test_never_returns_empty_plan():
    signals = {
        "intent": "UNKNOWN",
        "confidence": 0.2,
        "is_ambiguous": True,
        "filters": {},
        "flags": {},
    }

    plan = run_plan(signals)

    assert len(plan.steps) >= 1
    assert plan.steps[0].source == RetrievalSource.LOCAL


# -------------------------------------------------------------------
# Determinism test
# -------------------------------------------------------------------

def test_deterministic_planning():
    signals = {
        "intent": "PROCEDURAL",
        "confidence": 0.8,
        "is_ambiguous": False,
        "filters": {},
        "flags": {"is_question": True},
    }

    plan1 = run_plan(signals)
    plan2 = run_plan(signals)

    assert plan1.to_dict() == plan2.to_dict()


# -------------------------------------------------------------------
# Manual runner
# -------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_personal_query_local_only,
        test_factual_query_global_required,
        test_mixed_local_and_global_query,
        test_ambiguous_query_reduces_scope,
        test_source_hint_local_only,
        test_source_hint_global_only,
        test_never_returns_empty_plan,
        test_deterministic_planning,
    ]

    for t in tests:
        t()
        print(f"✔ {t.__name__} passed")

    print("\nAll planner tests passed ✅")
