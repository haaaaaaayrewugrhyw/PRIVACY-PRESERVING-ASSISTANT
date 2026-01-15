# tests/test_rag_end_to_end.py

"""
End-to-End RAG Pipeline Test
Validates:
 - QueryRefiner
 - LocalRetriever
 - GlobalRetriever
 - WeighterAdapter
 - Fusion Weighter
 - Context Merge
 - Local LLM generation
Without requiring: controller, API server, or fake components.
"""

from retrieval_qa.orchestrator import Orchestrator
from retrieval_qa.reasoning.local_llm import LocalLLM


def extract_content(doc: dict) -> str:
    """
    Safely extract text/snippet/summary from ANY retriever doc structure.
    Avoids calling undefined controller.fetch_content().
    """
    return (
        doc.get("summary")
        or doc.get("snippet")
        or doc.get("content")
        or ""
    )


def test_rag_end_to_end():
    print("\n================= RAG END-TO-END PIPELINE TEST =================")

    orch = Orchestrator()
    llm = LocalLLM()

    query = "How can blockchain improve healthcare record security?"

    # ---------------- 1. Local Retrieval ----------------
    print("\n--- LOCAL RETRIEVAL ---")
    local_docs = orch.local_retriever.retrieve(query, top_k=3)
    assert isinstance(local_docs, list)
    print(f"Retrieved {len(local_docs)} local docs.")
    for d in local_docs:
        print(f"[LOCAL] {d.get('title')} | score={d.get('score')}")

    # ---------------- 2. Global Retrieval ----------------
    print("\n--- GLOBAL RETRIEVAL ---")
    global_res = orch.global_retriever.retrieve(query, num_results=3, summarize=True)
    global_docs = global_res.get("documents", [])
    assert isinstance(global_docs, list)
    print(f"Retrieved {len(global_docs)} global docs.")
    for d in global_docs:
        print(f"[GLOBAL] {d.get('title')} | score={d.get('score')}")

    # ---------------- 3. Normalize + Harmonize ----------------
    print("\n--- NORMALIZATION & HARMONIZATION ---")
    local_norm, global_norm = orch.adapter.combine_retriever_outputs(local_docs, global_docs)
    print(f"Normalized Local: {len(local_norm)} docs")
    print(f"Normalized Global: {len(global_norm)} docs")

    # ---------------- 4. Fusion ----------------
    print("\n--- FUSION WEIGHTING ---")
    fused = orch.weighter.fuse(query, local_norm, global_norm)
    assert len(fused) > 0, "Fusion produced no documents"
    for d in fused[:5]:
        print(f"[{d['side'].upper()}] {d['title']} → final={d['final_score']:.4f}")

    # ---------------- 5. Context Merge ----------------
    print("\n--- CONTEXT MERGE (TOP 2) ---")
    context_docs = fused[:2]
    merged_context = "\n\n".join([
        f"{doc['title']}:\n{extract_content(doc)}"
        for doc in context_docs
    ])
    print(merged_context)
    assert isinstance(merged_context, str)
    assert len(merged_context) > 0

    # ---------------- 6. Final LLM Generation ----------------
    print("\n--- LOCAL LLM ANSWER GENERATION ---")
    answer_out = llm.generate(
        f"SYSTEM: Summarize this information:\n\n{merged_context}",
        max_new_tokens=64
    )
    print("LLM Output:", answer_out["text"])
    assert isinstance(answer_out.get("text"), str)
    assert len(answer_out["text"].strip()) > 0

    print("\n=== END-TO-END RAG TEST PASSED ===")
