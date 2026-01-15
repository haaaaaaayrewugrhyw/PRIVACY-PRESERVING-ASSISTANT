import pytest
import json
from retrieval_qa.orchestrator import Orchestrator

def print_docs(docs, label):
    print(f"\n--- {label.upper()} DOCUMENTS ---")
    if not docs:
        print("❌ No documents retrieved.")
        return
    for i, doc in enumerate(docs[:5]):
        title = doc.get("title") or doc.get("id") or f"Doc-{i+1}"
        score = doc.get("score") or 0.0
        url = doc.get("url", "")
        print(f"[{i+1}] {title[:100]} | score={score:.3f} | url={url}")

@pytest.mark.parametrize("query", [
    "explain blockchain-based medical record sharing in simple terms",
    "how does federated learning protect user data privacy",
])
def test_full_generation_trace(query):
    """
    Full pipeline trace:
      - Query refinement
      - Local retrieval
      - Global retrieval
      - Weighting + fusion
      - Iterative LLM generation
    """
    orch = Orchestrator()
    result = orch.run_query(query, max_iters=2, use_global=True)

    print("\n============================")
    print(f"QUERY: {query}")
    print("============================")

    # 1️⃣ Query refinement
    refined = result.get("meta", {}).get("refined_query", result.get("refined_query"))
    print(f"\n🔹 Refined query: {refined}")

    # 2️⃣ Local + Global retrieval inspection
    provenance = result.get("provenance", {})
    local_docs = provenance.get("local", [])
    global_docs = provenance.get("global", [])

    print_docs(local_docs, "local")
    print_docs(global_docs, "global")

    # 3️⃣ Fusion/weighting summary
    drafts = result.get("drafts", [])
    if drafts:
        print(f"\n🔸 Iterations generated: {len(drafts)}")

        for draft in drafts:
            print("\n----------------------------------------")
            print(f"🌀 Iteration {draft['iteration']} — Confidence: {draft['confidence']:.3f}")
            print(f"Tokens in/out: {draft.get('tokens_in')} / {draft.get('tokens_out')}")
            print("\nFused top sources:")
            for fdoc in draft.get("fused_top", []):
                title = fdoc.get("title", "N/A")
                src = fdoc.get("side", "?")
                print(f"   - {title[:80]} [{src}] score={fdoc.get('final_score', 0):.3f}")
            print("\nPartial Answer:")
            print(draft["answer"][:500])

    # 4️⃣ Final summary
    final_answer = result.get("final_answer", "")
    print("\n============================")
    print("✅ FINAL ANSWER:")
    print(final_answer[:700])
    print("============================\n")

    assert final_answer, "Final answer was empty!"
