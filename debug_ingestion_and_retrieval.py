"""
debug_ingestion_and_retrieval.py
--------------------------------
Read-only validation script for:

1. Ingestion quality
2. Chunking sanity
3. Embedding coverage
4. Basic FAISS retrieval behavior

NO mutations. Safe to run anytime.
"""

import sqlite3
import numpy as np
from pathlib import Path

from ingestion.index.vector_index import VectorIndex
from ingestion.embedding.embedder import Embedder


DB_PATH = "data/db/metadata.sqlite"
FAISS_DIR = "data/faiss"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------
# SQLite helpers
# ---------------------------------------------------------

def connect_db():
    return sqlite3.connect(DB_PATH)


def print_header(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# ---------------------------------------------------------
# INGESTION TESTS
# ---------------------------------------------------------

def test_document_coverage(conn):
    print_header("1️⃣ Document coverage")

    q = """
    SELECT
        COUNT(*) AS total,
        SUM(is_deleted = 0) AS active
    FROM documents;
    """
    row = conn.execute(q).fetchone()
    print(f"Total documents : {row[0]}")
    print(f"Active documents: {row[1]}")


def test_chunk_stats(conn):
    print_header("2️⃣ Chunk statistics by doc type")

    q = """
    SELECT
        doc_type,
        COUNT(*) AS chunks,
        AVG(token_count) AS avg_tokens
    FROM chunks
    JOIN documents USING(doc_id)
    GROUP BY doc_type;
    """
    for r in conn.execute(q):
        print(f"{r[0]:10s} | chunks={r[1]:4d} | avg_tokens={r[2]:.1f}")


def test_token_distribution(conn):
    print_header("3️⃣ Token count distribution")

    q = """
    SELECT
        MIN(token_count),
        MAX(token_count),
        AVG(token_count)
    FROM chunks;
    """
    r = conn.execute(q).fetchone()
    print(f"Min tokens: {r[0]}")
    print(f"Max tokens: {r[1]}")
    print(f"Avg tokens: {r[2]:.1f}")


def test_duplicate_chunks(conn):
    print_header("4️⃣ Duplicate chunk detection")

    q = """
    SELECT chunk_hash, COUNT(*)
    FROM chunks
    GROUP BY chunk_hash
    HAVING COUNT(*) > 1;
    """
    rows = conn.execute(q).fetchall()

    if not rows:
        print("✅ No duplicate chunks detected")
    else:
        print("❌ Duplicate chunks found:")
        for r in rows[:5]:
            print(r)


def test_ocr_quality_sample(conn):
    print_header("5️⃣ OCR quality sample (scanned PDFs)")

    q = """
    SELECT chunk_text
    FROM chunks
    JOIN documents USING(doc_id)
    WHERE file_name LIKE '%IC202%'
    LIMIT 3;
    """
    rows = conn.execute(q).fetchall()

    if not rows:
        print("⚠️ No OCR samples found")
        return

    for i, (text,) in enumerate(rows, 1):
        print(f"\n--- OCR Sample {i} ---")
        print(text[:500])


# ---------------------------------------------------------
# RETRIEVAL TESTS
# ---------------------------------------------------------

def run_retrieval_test(query: str, index_name: str, top_k: int = 5):
    embedder = Embedder(model_name=EMBEDDING_MODEL)
    index = VectorIndex(base_dir=FAISS_DIR)

    q_vec = embedder.embed_texts([query])
    scores, positions = index.search(
        index_name=index_name,
        query_vector=q_vec,
        top_k=top_k,
    )

    conn = connect_db()
    rows = []

    if len(positions) > 0:
        placeholders = ",".join("?" for _ in positions)
        sql = f"""
        SELECT
            embeddings.vector_pos,
            documents.file_name,
            documents.doc_type,
            chunks.chunk_text
        FROM embeddings
        JOIN chunks ON embeddings.chunk_id = chunks.chunk_id
        JOIN documents ON chunks.doc_id = documents.doc_id
        WHERE embeddings.faiss_index = ?
          AND embeddings.vector_pos IN ({placeholders})
        """
        params = [index_name, *positions.tolist()]
        rows = conn.execute(sql, params).fetchall()

    print(f"\nQuery: {query}")
    for score, pos in zip(scores, positions):
        match = next((r for r in rows if r[0] == pos), None)
        if match:
            print(f"\nScore: {score:.4f}")
            print(f"File : {match[1]}")
            print(f"Type : {match[2]}")
            print(f"Text : {match[3][:300]}...")


def test_retrieval():
    print_header("6️⃣ Document retrieval")
    run_retrieval_test(
        query="triple integral divergence theorem",
        index_name="document",
    )

    print_header("7️⃣ Resume retrieval")
    run_retrieval_test(
        query="machine learning experience skills",
        index_name="document",
    )

    print_header("8️⃣ Media retrieval")
    run_retrieval_test(
        query="romantic song lyrics love",
        index_name="media",
    )

    print_header("9️⃣ Cross-index contamination check")
    run_retrieval_test(
        query="surface integrals mathematics",
        index_name="media",
        top_k=3,
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    conn = connect_db()

    test_document_coverage(conn)
    test_chunk_stats(conn)
    test_token_distribution(conn)
    test_duplicate_chunks(conn)
    test_ocr_quality_sample(conn)

    test_retrieval()


if __name__ == "__main__":
    main()
