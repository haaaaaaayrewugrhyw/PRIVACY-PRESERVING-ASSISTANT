"""
embedder.py
-----------
Pure embedding engine.

Responsibilities:
- Load embedding models
- Encode text into vectors
- Return numpy arrays + metadata

Design constraints:
- stateless w.r.t storage
- deterministic
- thread-safe
- no routing / FAISS / DB logic
"""

from __future__ import annotations

import threading
from typing import List, Optional

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError as e:
    raise ImportError(
        "sentence-transformers is required for embedding/embedder.py"
    ) from e


# ---------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------

class Embedder:
    """
    Thread-safe embedding wrapper.

    One instance per process is recommended.
    """

    def __init__(
        self,
        *,
        model_name: str,
        device: str = "cpu",
        normalize: bool = True,
        batch_size: int = 32,
    ):
        """
        Parameters
        ----------
        model_name : str
            SentenceTransformer model name or local path
        device : str
            'cpu' or 'cuda'
        normalize : bool
            Whether to L2-normalize embeddings
        batch_size : int
            Encoding batch size
        """
        self.model_name = model_name
        self.device = device
        self.normalize = normalize
        self.batch_size = batch_size

        self._lock = threading.RLock()
        self._model: Optional[SentenceTransformer] = None

        # Defensive CUDA handling
        if self.device == "cuda":
            try:
                import torch
                if not torch.cuda.is_available():
                    self.device = "cpu"
            except Exception:
                self.device = "cpu"

    # -----------------------------------------------------------------
    # Model loading
    # -----------------------------------------------------------------

    def _load_model(self) -> SentenceTransformer:
        with self._lock:
            if self._model is None:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                )
            return self._model

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed multiple texts.

        Returns:
            np.ndarray of shape (N, D), dtype float32
        """
        if not texts:
            raise ValueError("embed_texts received empty input")

        cleaned = [t.strip() for t in texts if t and t.strip()]
        if not cleaned:
            raise ValueError("embed_texts received only empty texts")

        model = self._load_model()

        with self._lock:
            vectors = model.encode(
                cleaned,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize,
            )

        vectors = vectors.astype("float32")

        if not np.isfinite(vectors).all():
            raise ValueError("Non-finite values detected in embeddings")

        return vectors

    def embed_text(self, text: str) -> np.ndarray:
        """
        Embed a single text.

        Returns:
            np.ndarray of shape (D,)
        """
        return self.embed_texts([text])[0]

    # -----------------------------------------------------------------
    # Metadata helpers
    # -----------------------------------------------------------------

    def embedding_dim(self) -> int:
        """
        Return embedding dimensionality.
        """
        model = self._load_model()
        return model.get_sentence_embedding_dimension()

    def info(self) -> dict:
        """
        Return embedder metadata for audit & storage.
        """
        return {
            "model_name": self.model_name,
            "device": self.device,
            "normalize": self.normalize,
            "batch_size": self.batch_size,
            "embedding_dim": self.embedding_dim(),
        }
