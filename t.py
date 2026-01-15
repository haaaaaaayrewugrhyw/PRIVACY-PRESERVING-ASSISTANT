# # # # from retrieval_qa.query_understanding.query_parser import QueryParser
# # # # from retrieval_qa.query_understanding.intent_classifier import IntentClassifier
# # # # from retrieval_qa.query_understanding.ambiguity_detector import AmbiguityDetector


# # # # def debug_query(query: str):
# # # #     print("\n" + "=" * 80)
# # # #     print("RAW QUERY:", query)

# # # #     parser = QueryParser()
# # # #     intent = IntentClassifier(llm=None)
# # # #     ambiguity = AmbiguityDetector(llm=None)

# # # #     parsed = parser.parse(query)
# # # #     intent_out = intent.classify(parsed)
# # # #     ambiguity_out = ambiguity.detect(parsed)

# # # #     print("\n[1] PARSED QUERY")
# # # #     for k, v in parsed.items():
# # # #         print(f"{k}: {v}")

# # # #     print("\n[2] INTENT")
# # # #     print(intent_out)

# # # #     print("\n[3] AMBIGUITY")
# # # #     print(ambiguity_out)

# # # #     print("\nFINAL SIGNALS FOR PLANNER")
# # # #     print({
# # # #         "intent": intent_out["intent"],
# # # #         "confidence": intent_out["confidence"],
# # # #         "is_ambiguous": ambiguity_out["is_ambiguous"],
# # # #         "filters": parsed["filters"],
# # # #         "flags": parsed["flags"],
# # # #     })


# # # # if __name__ == "__main__":
# # # #     queries = [
# # # #         "Show my resume",
# # # #         "Compare my notes with latest AI research",
# # # #         "Improve performance",
# # # #         "Transformer",
# # # #         "asdf qwer zxcv",
# # # #         "How to deploy federated learning model",
# # # #     ]

# # # #     for q in queries:
# # # #         debug_query(q)
# # # """
# # # Manual end-to-end test for Query Understanding + Retrieval Planning.

# # # What this tests:
# # # - Raw query → parsed signals
# # # - Intent classification
# # # - Ambiguity detection
# # # - Retrieval planning output

# # # NO retrieval execution
# # # NO embeddings
# # # NO LLM calls

# # # This file is for HUMAN INSPECTION.
# # # """

# # # from pprint import pprint

# # # from retrieval_qa.query_understanding.query_parser import QueryParser
# # # from retrieval_qa.query_understanding.intent_classifier import IntentClassifier
# # # from retrieval_qa.query_understanding.ambiguity_detector import AmbiguityDetector
# # # from retrieval_qa.planning.retrieval_planner import RetrievalPlanner


# # # def run_query(query: str):
# # #     print("\n" + "=" * 100)
# # #     print(f"RAW QUERY: {query}")

# # #     # ----------------------------
# # #     # Query Understanding
# # #     # ----------------------------
# # #     parser = QueryParser()
# # #     intent_clf = IntentClassifier(llm=None)        # rule-only
# # #     ambiguity_det = AmbiguityDetector(llm=None)    # rule-only

# # #     parsed = parser.parse(query)
# # #     intent_out = intent_clf.classify(parsed)
# # #     ambiguity_out = ambiguity_det.detect(parsed)

# # #     signals = {
# # #         "intent": intent_out["intent"],
# # #         "confidence": intent_out["confidence"],
# # #         "is_ambiguous": ambiguity_out["is_ambiguous"],
# # #         "filters": parsed["filters"],
# # #         "flags": parsed["flags"],
# # #     }

# # #     print("\n[1] PARSED QUERY")
# # #     pprint(parsed)

# # #     print("\n[2] INTENT")
# # #     pprint(intent_out)

# # #     print("\n[3] AMBIGUITY")
# # #     pprint(ambiguity_out)

# # #     print("\n[4] SIGNALS TO PLANNER")
# # #     pprint(signals)

# # #     # ----------------------------
# # #     # Retrieval Planning
# # #     # ----------------------------
# # #     planner = RetrievalPlanner()
# # #     plan = planner.build_plan(signals)

# # #     print("\n[5] RETRIEVAL PLAN (OBJECT)")
# # #     pprint(plan)

# # #     print("\n[6] RETRIEVAL PLAN (SERIALIZED)")
# # #     pprint(plan.to_dict())


# # # if __name__ == "__main__":
# # #     test_queries = [
# # #         "Show my resume",
# # #         "What is attention mechanism?",
# # #         "Compare my notes with latest AI research",
# # #         "Improve performance",
# # #         "Transformer",
# # #         "Find my federated learning project files",
# # #         "Latest AI news today",
# # #     ]

# # #     for q in test_queries:
# # #         run_query(q)
# # from retrieval_qa.retrieval.local_retriever import LocalRetriever

# # def run(query: str, k: int = 5):
# #     print("\n" + "=" * 80)
# #     print(f"QUERY: {query}")
# #     print("=" * 80)

# #     retriever = LocalRetriever()
# #     results = retriever.retrieve_with_metadata(query, top_k=5)


# #     if not results:
# #         print("❌ No results returned")
# #         return

# #     for i, r in enumerate(results, 1):
# #         print(f"[{i}] SCORE: {r['score']:.4f}")
# #         print(f"    FILE : {r['file_name']}")
# #         print(f"    PATH : {r['file_path']}")
# #         print(f"    TYPE : {r['doc_type']}")
# #         print(f"    TEXT : {r['chunk_text'][:200]}...")


# # if __name__ == "__main__":
# #     QUERIES = [
# #         # PERSONAL
# #         "show my resume",
# #         "federated learning project",
# #         "my notes on transformers",

# #         # FACTUAL (local-heavy)
# #         "attention mechanism explanation",
# #         "transformer architecture",

# #         # VAGUE / AMBIGUOUS
# #         "performance",
# #         "model",
# #         "AI",

# #         # FILE-TYPE SENSITIVE
# #         "presentation slides",
# #         "research paper pdf",

# #         # EDGE
# #         "asdfghjkl",
# #         "",
# #     ]

# #     for q in QUERIES:
# #         if q.strip():
# #             run(q)
# from retrieval_qa.retrieval.local_retriever import LocalRetriever
# from retrieval_qa.retrieval.index_router import IndexRouter

# queries = [
#     "show my resume",
#     "resume pdf",
#     "attention mechanism explanation",
#     "machine learning notes",
#     "AI",
#     "asdfghjkl",
# ]

# retriever = LocalRetriever()
# router = IndexRouter()

# for q in queries:
#     print("\n" + "=" * 90)
#     print("QUERY:", q)
#     print("=" * 90)

#     plan = router.route(
#         query=q,
#         faiss_indexes=retriever._faiss_indexes,
#         total_budget=10,
#     )

#     results = retriever.retrieve(
#         query=q,
#         top_k=5,
#         index_budget=plan,
#     )

#     for i, r in enumerate(results, 1):
#         print(f"\n[{i}] SCORE: {r['score']:.4f}")
#         print("    FILE :", r["file_name"])
#         print("    TYPE :", r["doc_type"])
#         print("    ROLE :", r["evidence_role"])
#         print("    PATH :", r["file_path"])
#         print("    TEXT :", r["chunk_text"][:300].replace("\n", " "), "...")
"""
Manual Local Retrieval Tester
=============================

Purpose:
--------
• Stress-test LocalRetriever quality
• Observe evidence selection behavior
• Debug retrieval intelligence
• NO planner, NO fusion, NO LLM

Run:
----
(.venv) python t.py
"""

from __future__ import annotations

import sys
from typing import List, Dict, Any

from retrieval_qa.retrieval.local_retriever import LocalRetriever
from retrieval_qa.utils.logger import get_logger

LOGGER = get_logger("manual_test")


# ============================================================
# Pretty printing helpers
# ============================================================

def print_divider(title: str) -> None:
    print("\n" + "=" * 90)
    print(f"QUERY: {title}")
    print("=" * 90)


def print_result(rank: int, result: Dict[str, Any]) -> None:
    print(f"\n[{rank}] SCORE : {result['score']:.4f}")
    print(f"FILE  : {result['file_name']}")
    print(f"TYPE  : {result['doc_type']}")
    print(f"PATH  : {result['file_path']}")

    print("EVIDENCE:")
    for i, ev in enumerate(result["evidence"][:2], start=1):
        snippet = ev["text"].replace("\n", " ")
        print(f"  ({i}) chunk_score={ev['score']:.4f}")
        print(f"      {snippet}...")


# ============================================================
# Manual test runner
# ============================================================

def run_queries(
    retriever: LocalRetriever,
    queries: List[str],
    top_k: int = 5,
) -> None:

    for q in queries:
        print_divider(q)

        try:
            results = retriever.retrieve(
                query=q,
                top_k=top_k,
            )
        except Exception as e:
            print(f"❌ ERROR: {e}")
            continue

        if not results:
            print("❌ NO RESULTS")
            continue

        for i, r in enumerate(results, start=1):
            print_result(i, r)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    LOGGER.info("Starting LocalRetriever manual test")

    retriever = LocalRetriever()

    # --------------------------------------------------------
    # Test query set (you should KEEP adding here)
    # --------------------------------------------------------

    TEST_QUERIES = [
        "show my resume",
        "resume pdf",
        "attention mechanism explanation",
        "machine learning notes",
        "research paper pdf",
        "AI",
        "asdfghjkl",
    ]

    run_queries(
        retriever=retriever,
        queries=TEST_QUERIES,
        top_k=5,
    )
