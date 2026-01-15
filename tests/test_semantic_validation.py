import pytest
from retrieval_qa.orchestrator import Orchestrator

@pytest.mark.parametrize("query,expected_keywords", [
    ("explain blockchain-based medical record sharing in simple terms",
     ["blockchain", "medical", "record", "sharing"]),
    ("how does federated learning ensure data privacy",
     ["federated", "privacy", "data", "learning"]),
    ("what is AI-powered diagnosis assistant",
     ["ai", "diagnosis", "assistant"]),
])
def test_semantic_relevance(query, expected_keywords):
    """
    Run semantic validation: ensures final answers contain topic-relevant keywords.
    """
    orch = Orchestrator()
    result = orch.run_query(query, max_iters=1)

    # Try extracting the answer from multiple possible fields
    answer = (
        result.get("answer")
        or result.get("final_answer")
        or result.get("response")
        or result.get("output")
        or ""
    ).lower()

    print("\n\n--- Semantic Validation ---")
    print(f"Query: {query}")
    print(f"Answer (truncated): {answer[:300]}...")

    found = [kw for kw in expected_keywords if kw.lower() in answer]
    missing = [kw for kw in expected_keywords if kw.lower() not in answer]

    print(f"✅ Found keywords: {found}")
    print(f"⚠️ Missing keywords: {missing}")

    # Pass if at least half of expected keywords are found
    assert len(found) >= len(expected_keywords) / 2, (
        f"Semantic mismatch: Only {len(found)} of {len(expected_keywords)} "
        f"keywords found ({found})"
    )
