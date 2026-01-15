from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple

import math
import re

from retrieval_qa.utils.logger import get_logger

LOGGER = get_logger("retrieval.evidence_scorer")


# ============================================================
# EvidenceScorer
# ============================================================

class EvidenceScorer:
    """
    Deterministic Evidence-Aware Ranker.

    This class decides:
        "Is this FILE good evidence for this QUERY?"

    Inputs:
        - Raw chunk-level retrieval hits
        - Query intent (optional but recommended)

    Outputs:
        - Ranked FILE-level evidence
        - Fully explainable scores
    """

    # --------------------------------------------------------
    # Initialization
    # --------------------------------------------------------

    def __init__(self) -> None:
        LOGGER.info("EvidenceScorer initialized")

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    def score(
        self,
        query: str,
        raw_chunks: List[Dict[str, Any]],
        intent: str | None = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Rank evidence deterministically.

        Args:
            query: user query
            raw_chunks: hydrated chunk-level results
            intent: inferred intent (e.g., resume, notes, explanation)
            top_k: max evidence to return

        Returns:
            Ranked list of FILE-level evidence dicts
        """

        if not raw_chunks:
            return []

        grouped = self._group_by_file(raw_chunks)

        scored_files: List[Dict[str, Any]] = []

        for file_id, chunks in grouped.items():
            evidence = self._score_single_file(
                query=query,
                chunks=chunks,
                intent=intent,
            )
            if evidence is not None:
                scored_files.append(evidence)

        scored_files.sort(
            key=lambda x: x["final_score"],
            reverse=True,
        )

        return scored_files[:top_k]

    # --------------------------------------------------------
    # Core scoring logic
    # --------------------------------------------------------

    def _score_single_file(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        intent: str | None,
    ) -> Dict[str, Any] | None:
        """
        Compute deterministic evidence score for one file.
        """

        doc = chunks[0]  # shared metadata

        semantic = self._semantic_score(chunks)
        coverage = self._coverage_score(chunks)
        intent_score = self._intent_compatibility(doc, intent)
        metadata = self._metadata_alignment(doc, query)
        authority = self._authority_score(chunks)
        penalty = self._negative_penalty(chunks)

        # Hard rejection
        if intent_score == 0.0:
            return None

        final = (
            semantic
            * coverage
            * intent_score
            * metadata
            * authority
            - penalty
        )

        return {
            # Identity
            "doc_id": doc["doc_id"],
            "file_name": doc["file_name"],
            "file_path": doc["file_path"],
            "doc_type": doc["doc_type"],

            # Content
            "chunks": chunks,

            # Scores (for explainability)
            "semantic_score": semantic,
            "coverage_score": coverage,
            "intent_score": intent_score,
            "metadata_score": metadata,
            "authority_score": authority,
            "penalty": penalty,
            "final_score": final,
        }

    # --------------------------------------------------------
    # Scoring components
    # --------------------------------------------------------

    def _semantic_score(self, chunks: List[Dict[str, Any]]) -> float:
        scores = [c["score"] for c in chunks]
        return max(scores)

    def _coverage_score(self, chunks: List[Dict[str, Any]]) -> float:
        # Reward multiple relevant chunks but cap growth
        count = len(chunks)
        return min(1.0, math.log1p(count) / 2.0)

    def _intent_compatibility(
        self,
        doc: Dict[str, Any],
        intent: str | None,
    ) -> float:
        if intent is None:
            return 1.0

        dtype = doc.get("doc_type")

        intent_map = {
            "resume": {"document"},
            "pdf": {"document"},
            "notes": {"document", "note"},
            "explanation": {"document"},
        }

        allowed = intent_map.get(intent)
        if not allowed:
            return 1.0

        return 1.0 if dtype in allowed else 0.0

    def _metadata_alignment(self, doc: Dict[str, Any], query: str) -> float:
        fname = doc.get("file_name", "").lower()
        q = query.lower()

        boost = 1.0

        if any(k in fname for k in q.split()):
            boost += 0.5

        if re.search(r"(resume|cv|notes)", fname):
            boost += 0.5

        return boost

    def _authority_score(self, chunks: List[Dict[str, Any]]) -> float:
        # Prefer substantial but not massive documents
        size = len(chunks)
        return min(1.0, math.log1p(size) / 3.0)

    def _negative_penalty(self, chunks: List[Dict[str, Any]]) -> float:
        text = " ".join(c["chunk_text"] for c in chunks).lower()

        # Stopword-heavy files
        if self._is_stopword_heavy(text):
            return 0.5

        # Extremely generic content
        if len(set(text.split())) < 50:
            return 0.3

        return 0.0

    # --------------------------------------------------------
    # Helpers
    # --------------------------------------------------------

    def _group_by_file(
        self,
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, List[Dict[str, Any]]]:
        grouped = defaultdict(list)
        for c in chunks:
            grouped[c["doc_id"]].append(c)
        return grouped

    def _is_stopword_heavy(self, text: str) -> bool:
        tokens = text.split()
        if not tokens:
            return True

        unique_ratio = len(set(tokens)) / len(tokens)
        return unique_ratio < 0.2
