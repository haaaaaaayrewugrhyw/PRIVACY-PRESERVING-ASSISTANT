"""
vector_index.py
---------------
FAISS-based vector index manager.

Responsibilities:
- create/load FAISS indexes
- add vectors incrementally
- persist indexes to disk
- perform raw similarity search

Design constraints:
- deterministic
- incremental by default
- no metadata logic
- no routing or chunking logic
"""

from __future__ import annotations

import os
import threading
from typing import Dict, Iterable, List, Tuple

import faiss
import numpy as np


# ---------------------------------------------------------------------
# VectorIndex
# ---------------------------------------------------------------------

class VectorIndex:
    """
    Manages one or more FAISS indexes on disk.

    Each logical index (e.g. 'text', 'media') maps to one FAISS file.
    """

    def __init__(
        self,
        *,
        base_dir: str,
        normalize: bool = True,
    ):
        self.base_dir = base_dir
        self.normalize = normalize
        self._lock = threading.RLock()

        os.makedirs(self.base_dir, exist_ok=True)

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _index_path(self, index_name: str) -> str:
        return os.path.join(self.base_dir, f"{index_name}.faiss")

    def _load_or_create(self, index_name: str, dim: int) -> faiss.Index:
        """
        Load an existing FAISS index or create a new one.
        """
        path = self._index_path(index_name)

        if os.path.exists(path):
            index = faiss.read_index(path)
            if index.d != dim:
                raise ValueError(
                    f"FAISS dimension mismatch for '{index_name}': "
                    f"{index.d} != {dim}"
                )
            return index

        # Cosine similarity via inner product + L2 normalization
        index = faiss.IndexFlatIP(dim)
        return index

    def _atomic_save(self, index_name: str, index: faiss.Index) -> None:
        """
        Atomically persist FAISS index to disk.
        """
        path = self._index_path(index_name)
        tmp_path = path + ".tmp"

        faiss.write_index(index, tmp_path)
        os.replace(tmp_path, path)

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def add_vectors(
        self,
        *,
        index_name: str,
        vectors: np.ndarray,
    ) -> List[int]:
        """
        Add vectors to an index incrementally.

        Parameters
        ----------
        index_name : str
            Logical index name
        vectors : np.ndarray
            Shape (N, D)

        Returns
        -------
        List[int]
            Vector positions inside the FAISS index
        """
        if not isinstance(vectors, np.ndarray):
            raise TypeError("vectors must be a numpy ndarray")

        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError("vectors must have shape (N, D) with N > 0")

        vectors = vectors.astype("float32")

        if not np.isfinite(vectors).all():
            raise ValueError("vectors contain NaN or Inf")

        if self.normalize:
            faiss.normalize_L2(vectors)

        with self._lock:
            dim = vectors.shape[1]
            index = self._load_or_create(index_name, dim)

            start = index.ntotal
            index.add(vectors)
            end = index.ntotal

            self._atomic_save(index_name, index)

            return list(range(start, end))

    def search(
        self,
        *,
        index_name: str,
        query_vector: np.ndarray,
        top_k: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform raw FAISS similarity search.

        Returns:
            (scores, positions)
        """
        if top_k <= 0:
            return np.array([]), np.array([])

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        query_vector = query_vector.astype("float32")

        if self.normalize:
            faiss.normalize_L2(query_vector)

        path = self._index_path(index_name)
        if not os.path.exists(path):
            return np.array([]), np.array([])

        with self._lock:
            index = faiss.read_index(path)
            if index.ntotal == 0:
                return np.array([]), np.array([])

            scores, positions = index.search(query_vector, top_k)
            return scores[0], positions[0]

    # -----------------------------------------------------------------
    # Explicit rebuild (manual, destructive)
    # -----------------------------------------------------------------

    def rebuild_index(
        self,
        *,
        index_name: str,
        vectors: np.ndarray,
    ) -> None:
        """
        Rebuild an index from scratch.

        ⚠️ DESTRUCTIVE. Use only during controlled re-ingestion.
        """
        if vectors.ndim != 2:
            raise ValueError("vectors must be 2D")

        vectors = vectors.astype("float32")

        if self.normalize:
            faiss.normalize_L2(vectors)

        with self._lock:
            dim = vectors.shape[1]
            path = self._index_path(index_name)

            if os.path.exists(path):
                os.remove(path)

            index = faiss.IndexFlatIP(dim)
            index.add(vectors)

            self._atomic_save(index_name, index)
