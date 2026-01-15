"""
Test suite for Query Understanding module.

Covers:
- QueryParser
- IntentClassifier
- AmbiguityDetector
- End-to-end behavior

Design principles:
- Deterministic
- No external services
- No LLM dependency
- Explainable assertions
"""

from retrieval_qa.query_understanding.query_parser import QueryParser
from retrieval_qa.query_understanding.intent_classifier import IntentClassifier
from retrieval_qa.query_understanding.ambiguity_detector import AmbiguityDetector


def run_query_understanding(query: str):
    """Helper to run full query understanding stack."""
    parser = QueryParser()
    intent = IntentClassifier(llm=None)  # force rule-only
    ambiguity = AmbiguityDetector(llm=None)

    parsed = parser.parse(query)
    intent_out = intent.classify(parsed)
    ambiguity_out = ambiguity.detect(parsed)

    return parsed, intent_out, ambiguity_out


# -------------------------------------------------------------------
# Core behavior tests
# -------------------------------------------------------------------

def test_personal_command_query():
    query = "Show my resume"
    parsed, intent, ambiguity = run_query_understanding(query)

    assert parsed["flags"]["is_command"] is True
    assert parsed["filters"]["source"] == "local"

    assert intent["intent"] == "PERSONAL"
    assert intent["confidence"] >= 0.6
    assert intent["signals"]["llm_used"] is False

    assert ambiguity["is_ambiguous"] is False


def test_factual_question_query():
    query = "What is attention mechanism"
    parsed, intent, ambiguity = run_query_understanding(query)

    assert parsed["flags"]["is_question"] is True
    assert intent["intent"] == "FACTUAL"
    assert intent["confidence"] >= 0.6

    assert ambiguity["is_ambiguous"] is False


def test_analytical_query():
    query = "Compare CNN vs Transformer"
    parsed, intent, ambiguity = run_query_understanding(query)

    assert intent["intent"] == "ANALYTICAL"
    assert intent["confidence"] >= 0.6
    assert ambiguity["is_ambiguous"] is False


# -------------------------------------------------------------------
# Ambiguity detection tests
# -------------------------------------------------------------------

def test_scope_ambiguity():
    query = "Transformer"
    _, intent, ambiguity = run_query_understanding(query)

    assert ambiguity["is_ambiguous"] is True
    assert "scope" in ambiguity["types"]
    assert ambiguity["ambiguity_score"] > 0.3


def test_constraint_ambiguity():
    query = "Improve performance"
    _, intent, ambiguity = run_query_understanding(query)

    assert ambiguity["is_ambiguous"] is True
    assert "constraint" in ambiguity["types"]


def test_structural_ambiguity():
    query = "Details"
    _, intent, ambiguity = run_query_understanding(query)

    assert ambiguity["is_ambiguous"] is True
    assert "structural" in ambiguity["types"]


# -------------------------------------------------------------------
# Mixed local + global intent signals
# -------------------------------------------------------------------

def test_mixed_source_query():
    query = "Compare my notes with latest AI research"
    parsed, intent, ambiguity = run_query_understanding(query)

    assert parsed["filters"]["source"] in ("local", "global")
    assert intent["intent"] in ("ANALYTICAL", "PERSONAL")
    assert ambiguity["is_ambiguous"] is False


# -------------------------------------------------------------------
# Edge cases
# -------------------------------------------------------------------

def test_empty_query():
    query = ""
    parsed, intent, ambiguity = run_query_understanding(query)

    assert parsed["tokens"] == []
    assert intent["intent"] == "UNKNOWN"
    assert ambiguity["is_ambiguous"] is False
    assert ambiguity["ambiguity_score"] == 0.0
 


def test_random_gibberish():
    query = "asdf qwer zxcv"
    parsed, intent, ambiguity = run_query_understanding(query)

    assert intent["intent"] in ("UNKNOWN", "FACTUAL")
    assert ambiguity["is_ambiguous"] is False
    assert ambiguity["ambiguity_score"] < 0.4



# -------------------------------------------------------------------
# Manual run (optional)
# -------------------------------------------------------------------

if __name__ == "__main__":
    tests = [
        test_personal_command_query,
        test_factual_question_query,
        test_analytical_query,
        test_scope_ambiguity,
        test_constraint_ambiguity,
        test_structural_ambiguity,
        test_mixed_source_query,
        test_empty_query,
        test_random_gibberish,
    ]

    for t in tests:
        t()
        print(f"✔ {t.__name__} passed")

    print("\nAll Query Understanding tests passed ✅")
