# tests/debug_rag_pipeline.py

from retrieval_qa.orchestrator import Orchestrator
from retrieval_qa.reasoning.local_llm import LocalLLM

def debug_rag(query: str):
    print("\n================ FULL RAG DEBUG ================\n")
    orch = Orchestrator()
    llm = orch.local_llm

    print(f"QUERY: {query}")

    # 1️⃣ LOCAL RETRIEVAL
    print("\n--- [1] LOCAL RETRIEVAL ---")
    local_docs = orch.local_retriever.retrieve(query, top_k=5)
    for d in local_docs:
        print(f"[LOCAL] {d.get('title')} | score={d.get('score')}")
    if not local_docs:
        print("No local documents found.")

    # 2️⃣ GLOBAL RETRIEVAL
    print("\n--- [2] GLOBAL RETRIEVAL ---")
    global_res = orch.global_retriever.retrieve(query, num_results=5, summarize=True)
    global_docs = global_res.get("documents", [])
    for d in global_docs:
        print(f"[GLOBAL] {d.get('title')} | score={d.get('score')}")
    if not global_docs:
        print("No global documents found.")

    # 3️⃣ NORMALIZATION + HARMONIZATION
    print("\n--- [3] NORMALIZATION & HARMONIZATION ---")
    local_norm, global_norm = orch.adapter.combine_retriever_outputs(local_docs, global_docs)
    print("Normalized Local:", len(local_norm))
    print("Normalized Global:", len(global_norm))

    # 4️⃣ FUSION WEIGHTING
    print("\n--- [4] FUSION WEIGHTING ---")
    fused = orch.weighter.fuse(query, local_norm, global_norm)
    for d in fused[:5]:
        print(f"[{d['side'].upper()}] {d.get('title')} | final={d['final_score']:.4f}")

    # 5️⃣ CONTEXT MERGE (TOP-3)
    print("\n--- [5] MERGED CONTEXT USED FOR LLM ---")
    context_docs = fused[:3]
    for d in context_docs:
        print(f"[CTX] {d.get('title')} (source={d.get('side')})")

    # Show built prompt
    print("\n--- [CONTEXT: FULL PROMPT TO LLM] ---")
    prompt = orch._build_prompt(
        original_query=query,
        refined_query=query,
        fused_docs=fused,
        local_norm=local_norm,
        global_norm=global_norm,
        intent="general",
    )
    print(prompt[:1500] + "\n...\n(PROMPT TRUNCATED)")  # avoid huge output

    # 6️⃣ FINAL ANSWER
    print("\n--- [6] LLM FINAL ANSWER] ---")
    answer = llm.generate(prompt, max_new_tokens=256)
    print("ANSWER:")
    print(answer["text"])
    print("\n--- END ---\n")



def test_debug_single_query():
    debug_rag("How can blockchain improve healthcare data security?")
