# retrieval_qa/fusion/weighter_adapter.py
"""
WeighterAdapter (Final Version)
-------------------------------
Bridges between retriever outputs, ScoreWeighter, and ScoreWeighterAdvanced.

Responsibilities:
 - Normalize document structures from local/global retrievers
 - Convert legacy (basic) weighter outputs into advanced-compatible docs
 - Ensure consistent scoring and metadata fields
 - Handle score harmonization between retrievers
 - Provide unified, ready-to-fuse outputs for downstream modules
"""

from __future__ import annotations
import hashlib
import numpy as np
import logging
from typing import List, Dict, Any, Tuple, Optional

from retrieval_qa.utils.logger import get_logger

LOGGER = get_logger("retrieval_qa.fusion.weighter_adapter")

# --------------------------------------------------------------
# Helper utilities
# --------------------------------------------------------------
np.set_printoptions(precision=6, suppress=False)

# -----------------------
# Numeric helpers
# -----------------------
def _safe_float(x, default: float = 0.0) -> float:
    """Robust cast to float; handle None, str, np types."""
    try:
        if x is None:
            return float(default)
        # if dict-like score container, try to get numeric inside
        if isinstance(x, (list, tuple, set)):
            x = next(iter(x), default)
        return float(x)
    except Exception:
        try:
            # try numpy conversion
            import numpy as _np
            return float(_np.asarray(x, dtype=float))
        except Exception:
            return float(default)


def _distance_to_sim(distance: float) -> float:
    """Convert a distance metric (e.g., L2) to a similarity-like score in [0,1]."""
    try:
        d = float(distance)
        if d <= 0:
            return 1.0
        return 1.0 / (1.0 + d)
    except Exception:
        return 0.0

def _hash_id(text: str) -> str:
    """Deterministically hash a text into a stable ID for document reference."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]



def _normalize_scores(scores):
    """Min-max normalize scores; returns numpy array of float64. Empty -> empty array."""
    arr = np.asarray(scores, dtype=float)
    if arr.size == 0:
        return np.array([], dtype=float)

    min_v, max_v = float(np.min(arr)), float(np.max(arr))
    if np.isclose(min_v, max_v):
        # all scores equal → normalize to 1.0
        return np.ones_like(arr, dtype=float)
    return ((arr - min_v) / (max_v - min_v)).astype(float)




def _harmonize_scales(local_scores: np.ndarray, global_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Re-scale scores to a shared dynamic range.
    If one side is empty, normalize the non-empty side and return empty array for the other.
    """
    # ensure numpy arrays of float
    l = np.asarray(local_scores, dtype=float) if local_scores is not None else np.array([], dtype=float)
    g = np.asarray(global_scores, dtype=float) if global_scores is not None else np.array([], dtype=float)

    if l.size == 0 and g.size == 0:
        return l, g
    if l.size == 0:
        return l, _normalize_scores(g)
    if g.size == 0:
        return _normalize_scores(l), g

    local_norm = _normalize_scores(l)
    global_norm = _normalize_scores(g)

    local_mean, global_mean = float(np.mean(local_norm)), float(np.mean(global_norm))
    scale = 1.0 if np.isclose(global_mean, 0.0) else (local_mean / global_mean)
    global_adj = np.clip(global_norm * scale, 0.0, 1.0)
    return local_norm, global_adj


def _debug_score_alignment(local_docs, global_docs, local_scaled, global_scaled):
    """Log comparison table of pre/post harmonization for transparency with full precision."""
    LOGGER.debug("\n--- Fusion Debug (Score Alignment, High Precision) ---")
    LOGGER.debug(f"{'TYPE':<8} {'TITLE':<45} {'OLD_SCORE':>12} {'NEW_SCORE':>12}")
    for d, s in zip(local_docs, local_scaled):
        try:
            old_score = float(d.get("score", 0.0))
        except (ValueError, TypeError):
            old_score = 0.0
        LOGGER.debug(
            f"{'LOCAL':<8} {d.get('title','')[:43]:<45} "
            f"{old_score:12.6f} {float(s):12.6f}"
        )

    for d, s in zip(global_docs, global_scaled):
        try:
            old_score = float(d.get("score", 0.0))
        except (ValueError, TypeError):
            old_score = 0.0
        LOGGER.debug(
            f"{'GLOBAL':<8} {d.get('title','')[:43]:<45} "
            f"{old_score:12.6f} {float(s):12.6f}"
        )
    LOGGER.debug("--- End High-Precision Fusion Debug ---\n")
    



# --------------------------------------------------------------
# Adapter class
# --------------------------------------------------------------

class WeighterAdapter:
    """
    Adapter between retriever outputs, ScoreWeighter, and ScoreWeighterAdvanced.

    Inputs:
      - From retrievers:
          [{'title': str, 'url': str, 'score': float, 'source': 'local'|'global', ...}]
      - From Basic Weighter (legacy):
          [{'doc_id': str, 'score': float}, ...]

    Output (Advanced-compatible):
      [
        {
          "doc_id": "unique",
          "title": str,
          "url": str,
          "score": float,
          "sim_score": float,
          "trust_score": float,
          "source": "local"|"global",
        }
      ]
    """

    def __init__(self, enable_harmonization: bool = True):
        self.logger = LOGGER
        self.enable_harmonization = enable_harmonization

    # ----------------------------------------------------------
    # Normalization for retriever outputs
    # ----------------------------------------------------------
    def normalize_docs(
        self,
        docs: List[Dict[str, Any]],
        source_type: str,
        score_key: str = "score",
        sim_key: Optional[str] = None,
        trust_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Normalize raw retriever docs into consistent advanced-weighter format."""
        if not docs:
            return []

                # -------------------------
        # Extract raw scores robustly
        # -------------------------
        alt_score_keys = [score_key, "score", "similarity", "sim", "relevance", "confidence", "rank_score"]
        raw_scores = []
        for d in docs:
            val = None
            for k in alt_score_keys:
                if isinstance(d, dict) and k in d and d.get(k) is not None:
                    val = d.get(k)
                    break
            # handle 'distance' specially (convert to similarity)
            if val is None and isinstance(d, dict) and "distance" in d and d.get("distance") is not None:
                val = _distance_to_sim(d.get("distance"))
            raw_scores.append(_safe_float(val, 0.0))

        norm_scores = _normalize_scores(raw_scores)
        normalized = []


        for i, d in enumerate(docs):
            title = d.get("title") or d.get("file_name") or f"{source_type.title()} Document {i+1}"
            url = d.get("url") or d.get("path") or f"{source_type}://{_hash_id(title or str(i))}"
            if not isinstance(url, str):
                url = str(url)

                        # flexible sim / trust extraction
            sim_candidates = [sim_key, "sim_score", "similarity", "sim", "score"] if sim_key else ["sim_score", "similarity", "sim"]
            trust_candidates = [trust_key, "trust_score", "confidence", "trust"] if trust_key else ["trust_score", "confidence", "trust"]

            sim_val = 0.0
            for sk in sim_candidates:
                if sk and isinstance(d, dict) and d.get(sk) is not None:
                    sim_val = _safe_float(d.get(sk), 0.0)
                    break

            trust_val = 0.5
            for tk in trust_candidates:
                if tk and isinstance(d, dict) and d.get(tk) is not None:
                    trust_val = _safe_float(d.get(tk), 0.5)
                    break

            normalized.append(
                {
                    "doc_id": d.get("doc_id") or _hash_id(url + title),
                    "title": title,
                    "url": url,
                    "score": float(norm_scores[i]),
                    "sim_score": sim_val,
                    "trust_score": trust_val,
                    "source": source_type,
                }
            )

        self.logger.debug(f"Normalized {len(normalized)} {source_type} docs.")
        return normalized

    # ----------------------------------------------------------
    # Cross-harmonization between retrievers
    # ----------------------------------------------------------
    def harmonize_sources(
        self,
        local_docs: List[Dict[str, Any]],
        global_docs: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Ensure score scaling consistency between local and global retrievers."""
        if not (local_docs and global_docs) or not self.enable_harmonization:
            return local_docs, global_docs

        local_scores = np.array([d["score"] for d in local_docs])
        global_scores = np.array([d["score"] for d in global_docs])
        loc_scaled, glob_scaled = _harmonize_scales(local_scores, global_scores)

        for i, s in enumerate(loc_scaled):
            local_docs[i]["score"] = float(s)
        for j, s in enumerate(glob_scaled):
            global_docs[j]["score"] = float(s)

        _debug_score_alignment(local_docs, global_docs, loc_scaled, glob_scaled)
        self.logger.info(
            "Score harmonization applied between local (%d) and global (%d) retrievers.",
            len(local_docs),
            len(global_docs),
        )

        return local_docs, global_docs

    # ----------------------------------------------------------
    # Legacy conversion support
    # ----------------------------------------------------------
    def from_basic_weighter_output(
        self,
        fused_results: List[Dict[str, Any]],
        local_lookup: Dict[str, Dict[str, Any]],
        global_lookup: Dict[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Convert legacy ScoreWeighter output to advanced-compatible structure.
        Restores titles, urls, and trust/sim metadata using retriever lookups.
        """
        normalized = []
        for entry in fused_results:
            doc_id = entry.get("doc_id")
            side = "local" if doc_id in local_lookup else "global"
            base = local_lookup.get(doc_id) or global_lookup.get(doc_id, {})

            normalized.append(
                {
                    "doc_id": doc_id,
                    "title": base.get("title", f"{side.title()} Doc {doc_id}"),
                    "url": base.get("url", f"{side}://{doc_id}"),
                    "score": float(entry.get("score", 0.0)),
                    "sim_score": float(base.get("sim_score", 0.0)),
                    "trust_score": float(base.get("trust_score", 0.5)),
                    "source": side,
                }
            )

        self.logger.debug(f"Adapted {len(normalized)} docs from basic weighter → advanced format.")
        return normalized

    # ----------------------------------------------------------
    # Unified retriever output normalization
    # ----------------------------------------------------------
    def combine_retriever_outputs(
        self,
        local_docs: List[Dict[str, Any]],
        global_docs: List[Dict[str, Any]],
        sim_key: Optional[str] = None,
        trust_key: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Normalize and optionally harmonize local & global retriever outputs.
        Handles both list-based retrievers and dict-based global retrievers
        like: { "documents": [...] }.
        """

        # --- SAFETY FIX: handle global outputs in dict format ---
        if isinstance(local_docs, dict) and "documents" in local_docs:
            local_docs = local_docs.get("documents", []) or []

        if isinstance(global_docs, dict) and "documents" in global_docs:
            global_docs = global_docs.get("documents", []) or []

        # Now both are guaranteed to be lists
        local_norm = self.normalize_docs(local_docs, "local", sim_key=sim_key, trust_key=trust_key)
        global_norm = self.normalize_docs(global_docs, "global", sim_key=sim_key, trust_key=trust_key)

        # Harmonize between the two lists
        local_final, global_final = self.harmonize_sources(local_norm, global_norm)

        self.logger.info(
            f"Prepared {len(local_final)} local and {len(global_final)} global docs for fusion."
        )

        return local_final, global_final


    # ----------------------------------------------------------
    # Full automation: Retriever → Advanced Weighter
    # ----------------------------------------------------------
    def auto_prepare_for_fusion(
        self,
        local_retriever_output: List[Dict[str, Any]],
        global_retriever_output: List[Dict[str, Any]],
        sim_key: Optional[str] = None,
        trust_key: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Complete automatic pipeline step:
         - Normalizes retriever outputs
         - Harmonizes scoring scales
         - Returns ready-to-fuse doc lists for ScoreWeighterAdvanced
        """
        self.logger.info("Auto-preparing retriever outputs for advanced fusion...")
        local_docs, global_docs = self.combine_retriever_outputs(
            local_retriever_output, global_retriever_output, sim_key=sim_key, trust_key=trust_key
        )
        return local_docs, global_docs

    # ----------------------------------------------------------
    # Debug / preview helper
    # ----------------------------------------------------------
    def preview_fused_sources(
        self,
        local_docs: List[Dict[str, Any]],
        global_docs: List[Dict[str, Any]],
        top_n: int = 3,
    ) -> None:
        print("\n--- Fused Sources Preview ---")
        for i, d in enumerate(local_docs[:top_n]):
            title = str(d.get("title", "") or "")
            url = str(d.get("url", "") or "")
            score = float(d.get("score", 0.0))
            print(f"[L{i+1}] {title} | score={score:.3f} | url={url}")
        for j, d in enumerate(global_docs[:top_n]):
            title = str(d.get("title", "") or "")
            url = str(d.get("url", "") or "")
            score = float(d.get("score", 0.0))
            print(f"[G{j+1}] {title} | score={score:.3f} | url={url}")
        print("--- End Preview ---\n")

# --------------------------------------------------------------
# CLI / Manual test
# --------------------------------------------------------------
if __name__ == "__main__":
    LOGGER.info("Testing WeighterAdapter...")
    adapter = WeighterAdapter(enable_harmonization=True)

    local_raw = [
        {"title": "Local Doc 1", "score": 0.85, "sim_score": 0.9},
        {"title": "Local Doc 2", "score": 0.6, "sim_score": 0.7},
    ]
    global_raw = [
        {"title": "Global Doc 1", "score": 12.0, "sim_score": 0.8},
        {"title": "Global Doc 2", "score": 9.0, "sim_score": 0.6},
    ]

    local_norm, global_norm = adapter.auto_prepare_for_fusion(local_raw, global_raw)
    print("Normalized Local:", local_norm)
    print("Normalized Global:", global_norm)
