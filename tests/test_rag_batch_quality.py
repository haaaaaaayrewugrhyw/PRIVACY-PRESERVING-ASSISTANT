# tests/test_rag_batch_quality.py

"""
Batch RAG Quality Evaluator
----------------------------

Evaluates:
 - Local Retrieval Quality
 - Global Retrieval Quality
 - Fusion Accuracy
 - Context Relevance
 - LLM Answer Relevance

Outputs a structured report for each query and an overall score.
"""

from retrieval_qa.orchestrator import Orchestrator
from retrieval_qa.reasoning.local_llm import LocalLLM
import numpy as np


# --------------------------
# Semantic similarity helper
# --------------------------
def simple_similarity(a: str, b: str) -> float:
    """Lightweight similarity score based on word overlap."""
    if not a or not b:
        return 0.0
    a_words = set(a.lower().split())
    b_words = set(b.lower().split())
    return len(a_words & b_words) / max(1, len(a_words | b_words))


# --------------------------
# Core evaluator
# --------------------------
def evaluate_single_query(orch, query: str, gold_answer: str = None):
    print("\n========================================")
    print(f"🔍 QUERY: {query}")
    print("========================================")

    # Run full pipeline
    result = orch.run_query(query, max_iters=1, use_global=True)

    local_docs = result["provenance"]["local"]
    global_docs = result["provenance"]["global"]
    answer = result["final_answer"]

    # 1️⃣ LOCAL RETRIEVAL SCORE
    local_relevance_scores = [simple_similarity(query, d.get("title", "")) for d in local_docs]
    local_quality = np.mean(local_relevance_scores) if local_relevance_scores else 0.0

    # 2️⃣ GLOBAL RETRIEVAL SCORE
    global_relevance_scores = [simple_similarity(query, d.get("title", "")) for d in global_docs]
    global_quality = np.mean(global_relevance_scores) if global_relevance_scores else 0.0

    # 3️⃣ FUSION ACCURACY SCORE
    fused_top = result["drafts"][0]["fused_top"]
    fusion_scores = [d["final_score"] for d in fused_top]
    fusion_quality = float(np.mean(fusion_scores)) if fusion_scores else 0.0

    # 4️⃣ ANSWER QUALITY SCORE
    if gold_answer:
        answer_quality = simple_similarity(answer, gold_answer)
    else:
        # If no gold answer, approximate by similarity between query and answer
        answer_quality = simple_similarity(query, answer)

    # Weighted total score
    total_score = (
        0.2 * local_quality +
        0.2 * global_quality +
        0.3 * fusion_quality +
        0.3 * answer_quality
    )

    # Print detailed evaluation
    print("\n📌 Local Retrieval Quality:", round(local_quality, 3))
    print("📌 Global Retrieval Quality:", round(global_quality, 3))
    print("📌 Fusion Quality:", round(fusion_quality, 3))
    print("📌 Answer Quality:", round(answer_quality, 3))
    print("➡️  TOTAL SCORE:", round(total_score, 3))

    return {
        "query": query,
        "answer": answer,
        "local_quality": float(local_quality),
        "global_quality": float(global_quality),
        "fusion_quality": float(fusion_quality),
        "answer_quality": float(answer_quality),
        "total_score": float(total_score)
    }


# --------------------------
# Batch Runner
# --------------------------
def test_rag_batch_quality():
    orch = Orchestrator()
    
    # Add your queries here
    QUERIES = [
        "How can blockchain improve healthcare security?",
        "What is federated learning?",
        "Explain privacy preserving retrieval systems.",
        "How does zero-knowledge proof work?",
        "How can robots walk on uneven terrain?"
    ]

    print("\n==========================")
    print("🧪 BATCH RAG QUALITY TEST")
    print("==========================\n")

    results = []
    for q in QUERIES:
        results.append(evaluate_single_query(orch, q))

    # Summary
    scores = [r["total_score"] for r in results]
    avg_score = float(np.mean(scores))
    print("\n========================================")
    print("📊 OVERALL RAG QUALITY SCORE:", round(avg_score, 3))
    print("========================================")

    # Ensure pipeline works (low bar)
    assert avg_score > 0.05, "Overall RAG score too low — pipeline likely broken."

    print("\n=== BATCH RAG QUALITY TEST FINISHED ===\n")
