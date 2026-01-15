# tests/test_retrieval_flow.py
import pytest
from retrieval_qa.orchestrator import Orchestrator

@pytest.fixture(scope="module")
def orch():
    """Initialize the orchestrator once for all retrieval tests."""
    return Orchestrator()

def test_query_refinement(orch):
    query = "explain blockchain-based medical record sharing"
    refined = orch.query_refiner.refine(query)
    print("\n--- Query Refinement ---")
    print("Input:", query)
    print("Refined:", refined)
    assert isinstance(refined, dict)
    assert any(k in refined for k in ("query", "base"))
    print("Detected query key:", "query" if "query" in refined else "base")


def test_local_retrieval(orch):
    query = "blockchain medical data sharing"
    results = orch.local_retriever.retrieve(query, top_k=3)
    print("\n--- Local Retrieval ---")
    for r in results:
        print(f"Title: {r.get('title')} | Snippet: {r.get('snippet','')[:150]}")
    assert len(results) > 0, "Local retriever returned no results"

def test_global_retrieval(orch):
    query = "blockchain healthcare records"
    results = orch.global_retriever.retrieve(query, num_results=3, summarize=True)
    docs = results.get("documents", [])
    print("\n--- Global Retrieval ---")
    for r in docs:
        print(f"Title: {r.get('title')} | URL: {r.get('url')} | Summary: {r.get('summary','')[:150]}")
    assert isinstance(docs, list)
