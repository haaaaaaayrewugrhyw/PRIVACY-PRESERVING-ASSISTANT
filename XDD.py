# retrieval_qa/retrieval/local_retriever.py
"""
LocalRetriever (pass 1 of 2)
----------------------------
Core initialization, config wiring, and resource loading for the local retrieval engine.

Pass 1 responsibilities:
 - Class skeleton and constructor
 - Load & validate FAISS index path and metadata file
 - Load embedding model for query encoding
 - Basic helper utilities (embedding, token estimate, path resolution)
 - Public methods: reload_index(), get_index_stats() (placeholders implemented)

Pass 2 will implement:
 - retrieve() with similarity scoring and thresholding
 - optional re-ranking, hierarchical clustering, and simple caching
 - utilities: retrieve_as_context(), warm_cache(), debug helpers
"""

from __future__ import annotations

import os
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Config & logger (pydantic-based config singleton)
from retrieval_qa.config.settings import config as rq_config
from retrieval_qa.utils.logger import get_logger

LOGGER = get_logger("retrieval_qa.retrieval.local_retriever")

# -------------------------------------------------------------------
# Helpers to safely read local files and generate text snippets
# -------------------------------------------------------------------
def _safe_read_file(path: str) -> str:
    """Safely read text from a local file (UTF-8, fallback to ignore errors)."""
    if not path or not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        try:
            with open(path, "rb") as f:
                return f.read().decode("utf-8", errors="ignore")
        except Exception:
            return ""
    except Exception:
        return ""


def _make_snippet(text: str, max_chars: int = 800) -> str:
    """Create a shortened preview snippet for retrieved documents."""
    if not text:
        return ""
    text = text.strip().replace("\n", " ")
    return text[:max_chars] + ("..." if len(text) > max_chars else "")

class LocalRetriever:
    """
    LocalRetriever interfaces with a FAISS index + metadata produced by drive_embedder.
    It is responsible for:
      - Loading index & metadata
      - Encoding queries with the project's embedding model
      - Offering retrieval utilities for higher-level pipeline modules

    Notes:
      - Initialization will attempt to infer index/metadata paths from config.
      - If the index or metadata cannot be found, an exception is raised.
    """

    def __init__(
        self,
        index_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
        default_top_k: int = 5,
    ):
        """
        Args:
            index_path: explicit path to FAISS index file (overrides config)
            metadata_path: explicit path to metadata file (overrides config)
            embedding_model_name: override embedding model (optional)
            default_top_k: default top-K for retrieval if not provided on calls
        """
        self._start_time = time.time()

        # Resolve model & paths from config (with safe fallbacks)
        try:
            global_cfg = rq_config.global_
            model_cfg = rq_config.model
        except Exception:
            LOGGER.exception("Config not loaded correctly; ensure retrieval_qa.config.settings is initialized.")
            raise

        # Inferred defaults
        project_root = Path(__file__).resolve().parents[2]
        # Common fallback locations (drive_embedder outputs)
        default_index_candidate = project_root / "drive_embedder" / "faiss_index.index"
        default_meta_candidate = project_root / "drive_embedder" / "faiss_meta.pkl"

        # Use explicit args first, then model/global config, then fallback candidate
        self.index_path = Path(index_path) if index_path else Path(
            getattr(global_cfg, "data_path", project_root / "drive_embedder" / "embeddings")
        ) / "faiss_index.index"
        # If specified path not exists, try fallback candidate
        if not self.index_path.exists() and default_index_candidate.exists():
            LOGGER.debug(f"Index path {self.index_path} not found; falling back to {default_index_candidate}")
            self.index_path = default_index_candidate

        self.metadata_path = Path(metadata_path) if metadata_path else Path(
            getattr(global_cfg, "data_path", project_root / "drive_embedder" / "embeddings")
        ) / "faiss_meta.pkl"
        if not self.metadata_path.exists() and default_meta_candidate.exists():
            LOGGER.debug(f"Metadata path {self.metadata_path} not found; falling back to {default_meta_candidate}")
            self.metadata_path = default_meta_candidate

        self.embedding_model_name = (
            embedding_model_name
            or (model_cfg.llm.embedding_model if getattr(model_cfg, "llm", None) else None)
            or "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.default_top_k = default_top_k

        # Internal resources
        self._index: Optional[faiss.Index] = None
        self._metadata: Optional[List[Dict[str, Any]]] = None
        self._embedder: Optional[SentenceTransformer] = None
        self._dim: Optional[int] = None

        LOGGER.info("LocalRetriever initialising with:")
        LOGGER.info("  index_path=%s", str(self.index_path))
        LOGGER.info("  metadata_path=%s", str(self.metadata_path))
        LOGGER.info("  embedding_model=%s", self.embedding_model_name)
        LOGGER.info("  default_top_k=%d", self.default_top_k)

        # Load resources (FAISS index, metadata, embedding model)
        self._load_resources()

    # -------------------------
    # Resource loading
    # -------------------------
    def _load_resources(self) -> None:
        """Load or validate FAISS index, metadata, and embedding model."""
        # Load FAISS index
        if not self.index_path.exists():
            LOGGER.error("FAISS index missing at path: %s", str(self.index_path))
            raise FileNotFoundError(f"FAISS index file not found: {self.index_path}")
        try:
            self._index = faiss.read_index(str(self.index_path))
            # index.d is dimension for many FAISS indices; use getattr fallback
            self._dim = getattr(self._index, "d", None) or getattr(self._index, "ntotal", None)
            LOGGER.info("Loaded FAISS index. ntotal=%d dim=%s", getattr(self._index, "ntotal", -1), str(self._dim))
        except Exception as e:
            LOGGER.exception("Failed to load FAISS index: %s", e)
            raise

        # Load metadata (support both pickle and json — try pickle first)
        if not self.metadata_path.exists():
            LOGGER.error("Metadata file missing at path: %s", str(self.metadata_path))
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")
        try:
            # Attempt pickle -> fallback JSON
            if str(self.metadata_path).endswith(".pkl") or str(self.metadata_path).endswith(".pickle"):
                import pickle

                with open(self.metadata_path, "rb") as fh:
                    meta = pickle.load(fh)
            else:
                with open(self.metadata_path, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
            # Ensure list-of-dict
            if not isinstance(meta, list):
                LOGGER.warning("Metadata file loaded but is not a list; attempting to coerce.")
                # if dict with 'entries' key, extract
                if isinstance(meta, dict) and "entries" in meta and isinstance(meta["entries"], list):
                    meta = meta["entries"]
                else:
                    raise ValueError("Unsupported metadata format (expected list of dicts).")
            self._metadata = meta
            LOGGER.info("Loaded metadata entries: %d", len(self._metadata))
        except Exception as e:
            LOGGER.exception("Failed to load metadata: %s", e)
            raise

        # Load embedding model (SentenceTransformer)
        try:
            LOGGER.info("Loading sentence-transformers model: %s", self.embedding_model_name)
            # For large models, consider lazy loading / local cache options
            self._embedder = SentenceTransformer(self.embedding_model_name)
            LOGGER.info("Embedding model loaded successfully.")
        except Exception as e:
            LOGGER.exception("Failed to load embedding model: %s", e)
            raise

    # -------------------------
    # Basic utilities
    # -------------------------
    def reload_index(self) -> None:
        """Reload FAISS index & metadata from disk (useful after updates)."""
        LOGGER.info("Reloading FAISS index and metadata from disk.")
        self._load_resources()
        LOGGER.info("Reload complete.")

    def get_index_stats(self) -> Dict[str, Any]:
        """Return basic stats about the currently loaded index & metadata."""
        ntotal = self._index.ntotal if self._index is not None else 0
        meta_len = len(self._metadata) if self._metadata is not None else 0
        return {
            "ntotal": int(ntotal),
            "metadata_entries": int(meta_len),
            "dimension": int(self._dim) if self._dim is not None else None,
            "embed_model": self.embedding_model_name,
            "index_path": str(self.index_path),
            "metadata_path": str(self.metadata_path),
        }

    def _encode_query(self, query: str) -> np.ndarray:
        """Encode a textual query into an embedding vector (float32)."""
        if not self._embedder:
            raise RuntimeError("Embedder model not available.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        vec = self._embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        # Ensure float32 and correct shape (1, dim)
        vec = np.array(vec, dtype="float32").reshape(1, -1)
        return vec

    def _estimate_token_count(self, text: str) -> int:
        """Rough token estimate: use 4 chars per token heuristic (min 1)."""
        if not text:
            return 1
        return max(1, len(text) // 4)

    # End of Pass 1
# retrieval_qa/retrieval/local_retriever.py  (Pass 2 — retrieval logic)

import heapq
import functools
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# continuing from Pass 1...
# (imports, LocalRetriever class, and helpers already defined above)

# ---------------------------------------------------------
# Extend the LocalRetriever class from Pass 1
# ---------------------------------------------------------

class LocalRetriever(LocalRetriever):  # extending the same class
    """
    Pass 2: Implements actual retrieval, re-ranking, caching, and context assembly.
    """

    # -------------------------
    # Main retrieval method
    # -------------------------
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: float = 0.1,
        return_scores: bool = False,
        rerank: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-K documents from the local FAISS index for a given query.

        Args:
            query: text query
            top_k: number of results (defaults to self.default_top_k)
            threshold: minimum similarity score (0–1) for inclusion
            return_scores: include FAISS similarity scores in output
            rerank: apply lightweight re-ranking (optional)

        Returns:
            list of dict entries from metadata with optional 'score'
        """
        if not query.strip():
            raise ValueError("Query must be non-empty.")
        if self._index is None or self._metadata is None:
            raise RuntimeError("FAISS index or metadata not loaded.")
        if not self._embedder:
            raise RuntimeError("Embedder not initialized.")

        top_k = top_k or self.default_top_k

        # Step 1: Encode query
        query_vec = self._encode_query(query)

        # Step 2: Perform FAISS search (L2 or cosine depending on index type)
        LOGGER.debug("Performing FAISS search for query: %s", query)
        D, I = self._index.search(query_vec, top_k * 3)  # overfetch for rerank
        scores, idxs = D[0], I[0]

        # Step 3: Convert distances to similarity if needed
        if self._index.metric_type == faiss.METRIC_INNER_PRODUCT:
            sims = scores  # already cosine similarities
        else:
            # Convert L2 distances -> cosine-like similarity (heuristic)
            # FIX: correct cosine-from-L2 conversion
            sims = 1.0 - (scores / 2.0)
            sims = np.clip(sims, 0.0, 1.0)


        # Step 4: Collect metadata matches
                # Step 4: Collect metadata matches with text enrichment
        retrieved = []
        for sim, idx in zip(sims, idxs):
            if idx < 0 or idx >= len(self._metadata):
                continue
            if sim < threshold:
                continue

            meta = dict(self._metadata[idx])

            # Extract text fields from embedder metadata
            text = (
    meta.get("full_text")
    or meta.get("text")
    or meta.get("text_snippet")
    or ""
)

            file_path = meta.get("file_path", "")

            # If text still empty, try loading raw file (failsafe)
            if not text and file_path and os.path.exists(file_path):
                text = _safe_read_file(file_path)

            snippet = (
    meta.get("snippet")
    or meta.get("text_snippet")
    or _make_snippet(text)
)
            doc_id = f"{meta.get('file_path','unknown')}#{meta.get('chunk_index', idx)}"
            title = (
    meta.get("title")
    or (Path(file_path).stem if file_path else f"Document_{idx}")
)
            # Build final doc dict with correct keys
            doc = {
                "doc_id": doc_id,
                "title": title,
                "url": meta.get("url") or f"local://{idx}",
                "text": text,
                "full_text": text,
                "snippet": snippet,
                "score": float(sim),
                "source": "local",
                "sim_score": float(meta.get("sim_score", 0.0)),
                "trust_score": float(meta.get("trust_score", 0.5)),
                "file_path": file_path,
                "chunk_index": meta.get("chunk_index")
            }

            retrieved.append(doc)



        # Step 5: Optional re-ranking by text-level semantic similarity
        if rerank and len(retrieved) > 1:
            try:
                reranked = self._semantic_rerank(query, retrieved)
                retrieved = reranked
            except Exception as e:
                LOGGER.warning("Re-ranking failed: %s", e)

        # Step 6: Return top_k results
        return retrieved[:top_k]

    # -------------------------
    # Reranking helper
    # -------------------------
    def _semantic_rerank(self, query: str, retrieved: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Lightweight semantic re-ranking using cosine similarity between
        query embedding and candidate text embeddings.
        """
        if not retrieved:
            return retrieved
        if not self._embedder:
            return retrieved

        # encode candidate text (use 'text' or 'content' key)
        # FIX: prevent OOM by limiting text length
        texts = [
            (r.get("full_text") or r.get("text") or r.get("snippet") or "")[:2000]
            for r in retrieved
        ]


        text_vecs = self._embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        query_vec = self._encode_query(query)
        sims = np.dot(text_vecs, query_vec.T).flatten()

        # attach updated scores and sort
        for r, s in zip(retrieved, sims):
            r["rerank_score"] = float(s)
        reranked = sorted(retrieved, key=lambda x: x["rerank_score"], reverse=True)
        return reranked

    # -------------------------
    # Context builder
    # -------------------------
    def retrieve_as_context(
        self,
        query: str,
        max_tokens: int = 1000,
        top_k: Optional[int] = None,
        **kwargs,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Retrieve results and build a concatenated context block that fits
        within the token budget (approximate).

        Returns:
            (context_text, provenance_list)
        """
        results = self.retrieve(query, top_k=top_k, **kwargs)
        if not results:
            return "", []

        context_parts = []
        total_tokens = 0
        kept = []

        for r in results:
            text = r.get("text") or r.get("content") or ""
            token_est = self._estimate_token_count(text)
            if total_tokens + token_est > max_tokens:
                break
            context_parts.append(text.strip())
            total_tokens += token_est
            kept.append(r)

        context = "\n\n".join(context_parts)
        return context, kept

    # -------------------------
    # Simple LRU cache wrapper
    # -------------------------
    @functools.lru_cache(maxsize=64)
    def cached_retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Cached variant of retrieve()."""
        return self.retrieve(query, top_k=top_k, return_scores=False)

    # -------------------------
    # Debug helper
    # -------------------------
    def preview_metadata(self, n: int = 3) -> None:
        """Print a few metadata entries for inspection."""
        if not self._metadata:
            LOGGER.warning("Metadata not loaded.")
            return
        LOGGER.info("Previewing first %d metadata entries:", n)
        for i, entry in enumerate(self._metadata[:n]):
            LOGGER.info("[%d] %s", i, json.dumps(entry, indent=2, ensure_ascii=False))

    # -------------------------
    # Optional vector normalization
    # -------------------------
    def _normalize_index(self) -> None:
        """Normalize FAISS index vectors if not already normalized."""
        if not self._index:
            raise RuntimeError("Index not loaded.")
        if not hasattr(self._index, "ntotal"):
            return
        LOGGER.info("Normalizing FAISS index vectors in-place...")
        faiss.normalize_L2(self._index.reconstruct_n(0, self._index.ntotal))
        LOGGER.info("Normalization complete.")

    # -------------------------
    # Optional interactive test
    # -------------------------
    def interactive_cli(self) -> None:
        """Quick CLI loop for testing retrieval manually."""
        print("\n[LocalRetriever CLI] Type your query or 'exit' to quit.\n")
        while True:
            q = input("Query> ").strip()
            if q.lower() in {"exit", "quit"}:
                break
            results = self.retrieve(q, top_k=3)
            print(f"\nTop {len(results)} results:")
            for i, r in enumerate(results):
                snippet = (r.get("text") or r.get("content") or "")[:200].replace("\n", " ")
                print(f"  [{i+1}] {snippet}...")
            print("\n---\n")







# retrieval_qa/retrieval/local_retriever.py
"""
LocalRetriever
--------------
Unified implementation preserving all Pass-1 and Pass-2 features.

Features preserved:
✔ FAISS loading
✔ Metadata loading (pickle/json)
✔ Query encoding
✔ Similarity search
✔ Thresholding
✔ Reranking
✔ Context building
✔ LRU caching
✔ Metadata preview
✔ Index normalization
✔ Interactive CLI
"""

from __future__ import annotations

import os
import json
import time
import functools
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from retrieval_qa.config.settings import config as rq_config
from retrieval_qa.utils.logger import get_logger

LOGGER = get_logger("retrieval_qa.retrieval.local_retriever")

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def _safe_read_file(path: str) -> str:
    if not path or not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        try:
            with open(path, "rb") as f:
                return f.read().decode("utf-8", errors="ignore")
        except Exception:
            return ""
    except Exception:
        return ""


def _make_snippet(text: str, max_chars: int = 800) -> str:
    if not text:
        return ""
    text = text.strip().replace("\n", " ")
    return text[:max_chars] + ("..." if len(text) > max_chars else "")

# -------------------------------------------------------------------
# LocalRetriever (single, correct class)
# -------------------------------------------------------------------

class LocalRetriever:
    """
    LocalRetriever interfaces with a FAISS index + metadata produced by drive_embedder.
    """

    def __init__(
        self,
        index_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
        default_top_k: int = 5,
    ):
        self._start_time = time.time()

        try:
            global_cfg = rq_config.global_
            model_cfg = rq_config.model
        except Exception:
            LOGGER.exception("Config not loaded correctly.")
            raise

        project_root = Path(__file__).resolve().parents[2]

        default_index = project_root / "drive_embedder" / "faiss_index.index"
        default_meta = project_root / "drive_embedder" / "faiss_meta.pkl"

        self.index_path = Path(index_path) if index_path else default_index
        self.metadata_path = Path(metadata_path) if metadata_path else default_meta

        self.embedding_model_name = (
            embedding_model_name
            or getattr(getattr(model_cfg, "llm", None), "embedding_model", None)
            or "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.default_top_k = default_top_k

        self._index: Optional[faiss.Index] = None
        self._metadata: Optional[List[Dict[str, Any]]] = None
        self._embedder: Optional[SentenceTransformer] = None
        self._dim: Optional[int] = None

        LOGGER.info("LocalRetriever initialising with:")
        LOGGER.info("  index_path=%s", self.index_path)
        LOGGER.info("  metadata_path=%s", self.metadata_path)
        LOGGER.info("  embedding_model=%s", self.embedding_model_name)
        LOGGER.info("  default_top_k=%d", self.default_top_k)

        self._load_resources()

    # ------------------------------------------------------------------
    # Resource loading
    # ------------------------------------------------------------------

    def _load_resources(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")

        self._index = faiss.read_index(str(self.index_path))
        self._dim = getattr(self._index, "d", None)

        LOGGER.info(
            "Loaded FAISS index. ntotal=%d dim=%s",
            self._index.ntotal,
            self._dim,
        )

        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")

        if self.metadata_path.suffix in {".pkl", ".pickle"}:
            import pickle
            with open(self.metadata_path, "rb") as f:
                meta = pickle.load(f)
        else:
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

        if not isinstance(meta, list):
            raise ValueError("Metadata must be a list of dicts")

        self._metadata = meta
        LOGGER.info("Loaded metadata entries: %d", len(meta))

        LOGGER.info("Loading embedding model: %s", self.embedding_model_name)
        self._embedder = SentenceTransformer(self.embedding_model_name)
        LOGGER.info("Embedding model loaded successfully")

    # ------------------------------------------------------------------
    # Basic utilities
    # ------------------------------------------------------------------

    def reload_index(self) -> None:
        LOGGER.info("Reloading FAISS index and metadata")
        self._load_resources()

    def get_index_stats(self) -> Dict[str, Any]:
        return {
            "ntotal": self._index.ntotal if self._index else 0,
            "metadata_entries": len(self._metadata) if self._metadata else 0,
            "dimension": self._dim,
            "embed_model": self.embedding_model_name,
            "index_path": str(self.index_path),
            "metadata_path": str(self.metadata_path),
        }

    def _encode_query(self, query: str) -> np.ndarray:
        if not query.strip():
            raise ValueError("Query must be non-empty")
        vec = self._embedder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vec.astype("float32")

    def _estimate_token_count(self, text: str) -> int:
        return max(1, len(text) // 4)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: float = 0.1,
        return_scores: bool = False,
        rerank: bool = True,
    ) -> List[Dict[str, Any]]:

        top_k = top_k or self.default_top_k
        query_vec = self._encode_query(query)

        D, I = self._index.search(query_vec, top_k * 3)
        distances, indices = D[0], I[0]

        # Correct similarity conversion
        if self._index.metric_type == faiss.METRIC_INNER_PRODUCT:
            sims = distances
        else:
            sims = 1.0 / (1.0 + distances)

        retrieved: List[Dict[str, Any]] = []

        for sim, idx in zip(sims, indices):
            if idx < 0 or idx >= len(self._metadata):
                continue
            if sim < threshold:
                continue

            meta = dict(self._metadata[idx])

            text = (
                meta.get("full_text")
                or meta.get("text")
                or meta.get("text_snippet")
                or ""
            )

            file_path = meta.get("file_path", "")
            if not text and file_path:
                text = _safe_read_file(file_path)

            snippet = (
                meta.get("snippet")
                or meta.get("text_snippet")
                or _make_snippet(text)
            )

            doc = {
                "doc_id": f"{file_path or 'doc'}#{meta.get('chunk_index', idx)}",
                "title": meta.get("title") or (Path(file_path).stem if file_path else f"Document_{idx}"),
                "url": meta.get("url") or f"local://{idx}",
                "text": text,
                "full_text": text,
                "snippet": snippet,
                "score": float(sim),
                "source": "local",
                "sim_score": float(meta.get("sim_score", 0.0)),
                "trust_score": float(meta.get("trust_score", 0.5)),
                "file_path": file_path,
                "chunk_index": meta.get("chunk_index"),
            }

            retrieved.append(doc)

        if rerank and len(retrieved) > 1:
            retrieved = self._semantic_rerank(query, retrieved)

        return retrieved[:top_k]

    # ------------------------------------------------------------------
    # Reranking
    # ------------------------------------------------------------------

    def _semantic_rerank(self, query: str, retrieved: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        texts = [
            (r.get("full_text") or r.get("snippet") or "")[:2000]
            for r in retrieved
        ]

        text_vecs = self._embedder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        query_vec = self._encode_query(query)
        sims = np.dot(text_vecs, query_vec.T).flatten()

        for r, s in zip(retrieved, sims):
            r["rerank_score"] = float(s)

        return sorted(retrieved, key=lambda x: x["rerank_score"], reverse=True)

    # ------------------------------------------------------------------
    # Context builder
    # ------------------------------------------------------------------

    def retrieve_as_context(
        self,
        query: str,
        max_tokens: int = 1000,
        top_k: Optional[int] = None,
        **kwargs,
    ) -> Tuple[str, List[Dict[str, Any]]]:

        results = self.retrieve(query, top_k=top_k, **kwargs)

        context_parts, total_tokens, kept = [], 0, []

        for r in results:
            text = r.get("text", "")
            tokens = self._estimate_token_count(text)
            if total_tokens + tokens > max_tokens:
                break
            context_parts.append(text.strip())
            total_tokens += tokens
            kept.append(r)

        return "\n\n".join(context_parts), kept

    # ------------------------------------------------------------------
    # Cache, debug, utilities
    # ------------------------------------------------------------------

    @functools.lru_cache(maxsize=64)
    def cached_retrieve(self, query: str, top_k: int = 5):
        return self.retrieve(query, top_k=top_k)

    def preview_metadata(self, n: int = 3) -> None:
        for i, m in enumerate(self._metadata[:n]):
            LOGGER.info("[%d] %s", i, json.dumps(m, indent=2, ensure_ascii=False))

    def _normalize_index(self) -> None:
        if not self._index:
            return
        LOGGER.info("Normalizing FAISS index vectors")
        faiss.normalize_L2(self._index.reconstruct_n(0, self._index.ntotal))

    def interactive_cli(self) -> None:
        print("\n[LocalRetriever CLI] Type your query or 'exit' to quit.\n")
        while True:
            q = input("Query> ").strip()
            if q.lower() in {"exit", "quit"}:
                break
            results = self.retrieve(q, top_k=3)
            for i, r in enumerate(results):
                print(f"[{i+1}] {r['snippet'][:200]}…")
