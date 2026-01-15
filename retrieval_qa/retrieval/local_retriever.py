from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval_qa.config.settings import config as rq_config
from retrieval_qa.utils.logger import get_logger
from retrieval_qa.retrieval.index_router import IndexRouter
from retrieval_qa.retrieval.evidence_scorer import EvidenceScorer

LOGGER = get_logger("retrieval.local")


class LocalRetriever:
    """
    Evidence-aware Local Retriever

    Responsibilities:
    -----------------
    ✔ Load FAISS indexes produced by ingestion
    ✔ Load ingestion SQLite metadata DB
    ✔ Encode query deterministically
    ✔ Perform routed vector search
    ✔ Hydrate chunk + document metadata
    ✔ Delegate ranking to EvidenceScorer

    Explicit NON-responsibilities:
    ------------------------------
    ✘ Query planning
    ✘ Global retrieval
    ✘ LLM reasoning
    ✘ Learned ranking
    """

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def __init__(self) -> None:
        LOGGER.info("Initializing LocalRetriever")
        LOGGER.info(f"Embedding model: {rq_config.model.llm.embedding_model}")
        LOGGER.info(f"Data root: {rq_config.global_.data_path}")

        # ---------- Paths ----------
        self.data_root = Path(rq_config.global_.data_path).resolve()
        self.faiss_dir = self.data_root / "faiss"
        self.db_path = self.data_root / "db" / "metadata.sqlite"

        # ---------- Models ----------
        self._embedder = SentenceTransformer(
            rq_config.model.llm.embedding_model
        )

        # ---------- Routing & Scoring ----------
        self._index_router = IndexRouter()
        self.evidence_scorer = EvidenceScorer()   # ✅ THIS WAS MISSING

        # ---------- State ----------
        self._indexes: Dict[str, faiss.Index] = {}
        self._db_conn: Optional[sqlite3.Connection] = None

        # ---------- Lazy init ----------
        self._load_faiss_indexes()
        self._connect_sqlite()
        self._initialized = True

    # ------------------------------------------------------------------
    # Lazy initialization
    # ------------------------------------------------------------------

    def _initialize_if_needed(self) -> None:
        if self._initialized:
            return

        self._load_faiss_indexes()
        self._connect_sqlite()
        self._initialized = True

    # ------------------------------------------------------------------
    # FAISS loading
    # ------------------------------------------------------------------

    def _load_faiss_indexes(self) -> None:
        if not self.faiss_dir.exists():
            LOGGER.warning("FAISS directory not found: %s", self.faiss_dir)
            return

        for index_path in sorted(self.faiss_dir.glob("*.faiss")):
            index_name = index_path.stem
            try:
                index = faiss.read_index(str(index_path))
                self._indexes[index_name] = index
                LOGGER.info(
                    "Loaded FAISS index '%s' | vectors=%d dim=%d",
                    index_name,
                    index.ntotal,
                    index.d,
                )
            except Exception as e:
                LOGGER.exception("Failed loading FAISS index %s: %s", index_path, e)

    # ------------------------------------------------------------------
    # SQLite
    # ------------------------------------------------------------------

    def _connect_sqlite(self) -> None:
        if not self.db_path.exists():
            LOGGER.warning("SQLite DB not found: %s", self.db_path)
            return

        self._db_conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._db_conn.row_factory = sqlite3.Row
        LOGGER.info("Connected to SQLite metadata DB")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        total_budget: int = 12,
        intent: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve ranked local evidence.

        Returns:
            Ranked DOCUMENT-level evidence (not raw chunks)
        """

        self._initialize_if_needed()

        if not query or not self._indexes:
            return []

        # -------------------------------
        # Route indexes (FIXED)
        # -------------------------------

        routing_plan = self._index_router.route(
            query=query,
            faiss_indexes=self._indexes,
            total_budget=total_budget,
        )

        LOGGER.info("Index routing plan: %s", routing_plan)

        if not routing_plan:
            return []

        query_vec = self._encode_query(query)

        raw_chunks: List[Dict[str, Any]] = []

        for index_name, k in routing_plan.items():
            index = self._indexes.get(index_name)
            if not index or index.ntotal == 0:
                continue

            k = min(k, index.ntotal)
            scores, ids = index.search(query_vec, k)

            for score, vector_pos in zip(scores[0], ids[0]):
                if vector_pos < 0:
                    continue

                hydrated = self._hydrate_vector(
                    index_name=index_name,
                    vector_pos=int(vector_pos),
                    score=float(score),
                )
                if hydrated:
                    raw_chunks.append(hydrated)

        if not raw_chunks:
            return []

        # -------------------------------
        # Evidence-aware scoring
        # -------------------------------

        scored_chunks = self.evidence_scorer.score(
    query=query,
    raw_chunks=raw_chunks,
    intent=intent,
    top_k=top_k * 3,
)

        return self._aggregate_documents(
            chunks=scored_chunks,
            top_k=top_k,
        )



    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _aggregate_documents(
    self,
    chunks: List[Dict[str, Any]],
    top_k: int,
) -> List[Dict[str, Any]]:
        """
        Aggregate chunk-level evidence into document-level results.
        Fully compatible with EvidenceScorer outputs.
        """

        docs: Dict[str, Dict[str, Any]] = {}

        for c in chunks:
            doc_id = c["doc_id"]

            # ✅ normalize score key
            chunk_score = (
                c.get("final_score")
                or c.get("score")
                or 0.0
            )

            if doc_id not in docs:
                docs[doc_id] = {
                    "doc_id": doc_id,
                    "file_name": c["file_name"],
                    "file_path": c["file_path"],
                    "doc_type": c["doc_type"],
                    "score": 0.0,
                    "evidence": [],
                }

            docs[doc_id]["score"] += float(chunk_score)

            docs[doc_id]["evidence"].append({
                "chunk_id": c.get("chunk_id"),
                "text": c.get("chunk_text"),
                "score": float(chunk_score),
            })

        # sort evidence inside each document
        for d in docs.values():
            d["evidence"].sort(
                key=lambda e: e["score"],
                reverse=True,
            )

        # rank documents
        ranked = sorted(
            docs.values(),
            key=lambda d: d["score"],
            reverse=True,
        )

        return ranked[:top_k]


    def _encode_query(self, query: str) -> np.ndarray:
        vec = self._embedder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        return vec

    def _hydrate_vector(
        self,
        index_name: str,
        vector_pos: int,
        score: float,
    ) -> Optional[Dict[str, Any]]:
        """
        FAISS vector → embedding → chunk → document
        """

        if not self._db_conn:
            return None

        cur = self._db_conn.cursor()

        cur.execute(
            """
            SELECT e.chunk_id
            FROM embeddings e
            WHERE e.faiss_index = ?
              AND e.vector_pos = ?
            """,
            (index_name, vector_pos),
        )
        emb = cur.fetchone()
        if not emb:
            return None

        cur.execute(
            """
            SELECT *
            FROM chunks
            WHERE chunk_id = ?
            """,
            (emb["chunk_id"],),
        )
        chunk = cur.fetchone()
        if not chunk:
            return None

        cur.execute(
            """
            SELECT *
            FROM documents
            WHERE doc_id = ?
              AND is_deleted = 0
            """,
            (chunk["doc_id"],),
        )
        doc = cur.fetchone()
        if not doc:
            return None

        return {
            "doc_id": doc["doc_id"],
            "chunk_id": chunk["chunk_id"],
            "chunk_text": chunk["chunk_text"],
            "file_name": doc["file_name"],
            "file_path": doc["file_path"],
            "doc_type": doc["doc_type"],
            "faiss_index": index_name,
            "vector_pos": vector_pos,
            "score": score,
            "source": "local",
        }
