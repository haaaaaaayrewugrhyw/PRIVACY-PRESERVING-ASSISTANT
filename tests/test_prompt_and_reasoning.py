# tests/test_prompt_and_reasoning.py
from retrieval_qa.orchestrator import Orchestrator

def test_prompt_and_reasoning():
    orch = Orchestrator()
    query = "explain blockchain-based medical record sharing in simple terms"
    result = orch.run_query(query, max_iters=1)

    print("\n--- Prompt Preview ---")
    prompt = orch._build_prompt(
        query,
        result["refined_query"],
        result["provenance"]["local"] + result["provenance"]["global"],
        result["provenance"]["local"],
        result["provenance"]["global"],
        result["intent"]
    )
    print(prompt[:1200])
    print("\n--- Model Output ---")
    print(result.get("final_answer","<empty>")[:500])

    assert isinstance(result, dict)
    assert "final_answer" in result
