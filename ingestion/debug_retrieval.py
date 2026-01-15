"""
debug_retrieval.py
------------------
Lightweight retrieval sanity-check tool.

PURPOSE:
- Test embedding quality
- Test FAISS retrieval wiring
- Test metadata resolution
- ZERO writes (read-only)

This file is intentionally simple and explicit.
"""

from __future__ import annotations

import argparse
from typing import List

import numpy as np

from .embedding.embedder import Embedder
from .index.vector_index import VectorIndex
from .index.metadata_store import MetadataStore
from .logs.logger import get_logger

LOGGER = get_logger("ingestion.debug_retrieval")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def pretty_print_results(results: List[dict]):
    print("\n" + "=" * 80)
    for i, r in enumerate(results, 1):
        print(f"[{i}] score_pos={r['vector_pos']}")
        print(f"    file : {r['file_name']}")
        print(f"    type : {r['doc_type']}")
        print(f"    text : {r['chunk_text'][:300].strip()}")
        print("-" * 80)
    print("=" * 80 + "\n")


# ---------------------------------------------------------------------
# Main retrieval probe
# ---------------------------------------------------------------------

def run_query(
    *,
    query: str,
    index_name: str,
    top_k: int,
    embedder: Embedder,
    vector_index: VectorIndex,
    metadata_store: MetadataStore,
):
    LOGGER.info("Query: %s", query)
    LOGGER.info("Index: %s | top_k=%d", index_name, top_k)

    # 1️⃣ Embed query
    query_vec = embedder.embed_text(query)

    # 2️⃣ FAISS search
    scores, positions = vector_index.search(
        index_name=index_name,
        query_vector=query_vec,
        top_k=top_k,
    )

    if len(positions) == 0:
        print("❌ No vectors found")
        return

    # 3️⃣ Resolve metadata
    rows = metadata_store.get_chunks_by_vector_positions(
        faiss_index=index_name,
        vector_positions=positions.tolist(),
    )

    # Preserve FAISS order
    pos_to_row = {r["vector_pos"]: r for r in rows}
    ordered = [
        pos_to_row[p]
        for p in positions
        if p in pos_to_row
    ]

    pretty_print_results(ordered)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser("Embedding Retrieval Debugger")

    parser.add_argument("--query", required=True)
    parser.add_argument("--index", required=True, help="document | media | note")
    parser.add_argument("--top-k", type=int, default=5)

    parser.add_argument("--db-path", required=True)
    parser.add_argument("--faiss-dir", required=True)

    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )

    args = parser.parse_args()

    # Init components (READ ONLY)
    metadata_store = MetadataStore(args.db_path)
    vector_index = VectorIndex(args.faiss_dir)

    embedder = Embedder(
        model_name=args.model,
        device="cpu",
    )

    run_query(
        query=args.query,
        index_name=args.index,
        top_k=args.top_k,
        embedder=embedder,
        vector_index=vector_index,
        metadata_store=metadata_store,
    )


if __name__ == "__main__":
    main()
