# retrieval_qa/fusion/weighter.py
"""
Fusion Weighter (Final Unified Version)
---------------------------------------
Adaptive, context-aware weighting system for merging local (C₁) and global (C₂)
retrieval outputs before feeding into the Merger.

Key Features:
 - Dynamic weighting between local & global sources
 - Intent-aware bias adjustment (from QueryRefiner)
 - Confidence fusion (retriever score + similarity + trust)
 - Temperature-scaled softmax calibration
 - Online feedback adaptation (EMA learning)
 - Explainable per-document breakdowns
 - Export/import of learned weights
"""

from __future__ import annotations
import numpy as np
import logging
import time
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, Counter

logger = logging.getLogger("retrieval_qa.fusion.weighter")
logger.addHandler(logging.NullHandler())


class ScoreWeighter:
    """
    Adaptive fusion and weighting mechanism combining local and global retriever outputs.

    Each retrieval pipeline returns docs with at least:
        {'doc_id': str, 'score': float, 'source': 'local' or 'global'}

    This class fuses them into a unified ranked list, using:
      - base local/global priors
      - per-query intent bias
      - score normalization and softmax calibration
      - feedback-driven EMA adaptation
    """

    DEFAULT_INTENT_BIAS = {
        "personal": (1.4, 0.6),
        "factual": (0.8, 1.2),
        "analytical": (1.0, 1.0),
        "comparative": (1.0, 1.0),
        "reasoning": (1.1, 0.9),
        "general": (1.0, 1.0),
    }

    def __init__(
        self,
        base_local: float = 0.6,
        base_global: float = 0.4,
        adaptive: bool = True,
        ema_alpha: float = 0.08,
        temperature: float = 1.0,
        min_weight: float = 1e-4,
        intent_bias_map: Optional[Dict[str, Tuple[float, float]]] = None,
    ):
        self.base_local = float(base_local)
        self.base_global = float(base_global)
        self.adaptive = adaptive
        self.ema_alpha = float(ema_alpha)
        self.temperature = max(0.01, float(temperature))
        self.min_weight = float(min_weight)
        self.intent_bias_map = intent_bias_map or self.DEFAULT_INTENT_BIAS

        self.feedback_counts = Counter()
        self.success_counts = Counter()
        self.history = []
        self._normalize_priors()

        logger.info(f"ScoreWeighter initialized → Local={self.base_local:.2f}, Global={self.base_global:.2f}")

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------
    def fuse(
        self,
        query: str,
        local_results: List[Dict],
        global_results: List[Dict],
        query_intent: Optional[str] = "general",
        use_confidence: bool = True,
        calibrate: bool = True,
    ) -> List[Dict]:
        """
        Fuse local & global retrieval results into a unified ranked list.

        Args:
            query: user query text
            local_results: [{'doc_id', 'score', 'sim_score'?, 'trust_score'?}, ...]
            global_results: same schema
            query_intent: optional intent string from QueryRefiner
            use_confidence: use similarity & trust metrics if available
            calibrate: apply softmax temperature scaling

        Returns:
            List of fused docs with fields:
              - doc_id, title, url, source
              - raw_score, final_score, weight
              - breakdown for explainability
        """
        local = [dict(d) for d in (local_results or [])]
        global_ = [dict(d) for d in (global_results or [])]
        if not local and not global_:
            return []

        # normalize retrieval scores
        local_scores = [d.get("score", 0.0) for d in local]
        global_scores = [d.get("score", 0.0) for d in global_]
        loc_norm = self._minmax(local_scores)
        glob_norm = self._minmax(global_scores)

        # weighting coefficients
        alpha_retr = 0.6
        alpha_sim = 0.3 if use_confidence else 0.0
        alpha_trust = 0.1 if use_confidence else 0.0

        # build candidate list
        candidates = []
        for docs, side, base_norm in [(local, "local", loc_norm), (global_, "global", glob_norm)]:
            for i, d in enumerate(docs):
                rnorm = base_norm[i] if i < len(base_norm) else 0.0
                sim = float(d.get("sim_score", 0.0))
                trust = float(d.get("trust_score", 0.5))
                raw = alpha_retr * rnorm + alpha_sim * sim + alpha_trust * trust

                # explicit per-side retriever scores for downstream visibility
                if side == "local":
                    local_score_val = float(rnorm)
                    global_score_val = 0.0
                else:
                    local_score_val = 0.0
                    global_score_val = float(rnorm)

                candidates.append({
                    "doc_id": d.get("doc_id") or d.get("url") or f"{side}-{hash(str(d))}",
                    "title": d.get("title"),
                    "url": d.get("url"),
                    "source": d.get("source", side),
                    "side": side,
                    "raw_score": raw,
                    "retriever_norm": rnorm,
                    "local_score": local_score_val,
                    "global_score": global_score_val,
                    "sim_score": sim,
                    "trust_score": trust,
                })


        # bias based on query intent
        intent = query_intent or "general"
        local_mul, global_mul = self.intent_bias_map.get(intent, (1.0, 1.0))
        for c in candidates:
            if c["side"] == "local":
                c["biased_raw"] = c["raw_score"] * (self.base_local * local_mul)
            else:
                c["biased_raw"] = c["raw_score"] * (self.base_global * global_mul)

        # apply calibration
                # apply calibration (robust)
        vals = np.array([c["biased_raw"] for c in candidates], dtype=float)

        if calibrate:
            weights = self._temperature_softmax(vals, temp=self.temperature)
        else:
            # defensive: avoid divide-by-zero or unexpected shapes
            total = float(np.sum(vals)) if vals.size > 0 else 0.0
            if vals.size == 0 or total == 0.0 or not np.isfinite(total):
                # uniform fallback
                weights = np.ones((len(candidates),), dtype=float) / max(1, len(candidates))
            else:
                weights = vals / total

        # final safety: ensure weights has exactly one entry per candidate and is finite
        if not isinstance(weights, np.ndarray) or weights.size != len(candidates):
            weights = np.ones((len(candidates),), dtype=float) / max(1, len(candidates))

        # guard against NaN/Inf and renormalize
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        s = float(np.sum(weights))
        if s <= 0.0:
            weights = np.ones((len(candidates),), dtype=float) / max(1, len(candidates))
        else:
            weights = weights / s


        # assign final weights
        fused = []
        for c, w in zip(candidates, weights):
            fused.append({
                "doc_id": c["doc_id"],
                "title": c.get("title"),
                "url": c.get("url"),
                "source": c.get("source"),
                "side": c["side"],
                # top-level explicit retriever scores for test / explainability
                "local_score": float(c.get("local_score", 0.0)),
                "global_score": float(c.get("global_score", 0.0)),
                "weight": float(max(w, self.min_weight)),
                "final_score": float(w),
                "breakdown": {
                    "retriever_norm": c["retriever_norm"],
                    "sim_score": c["sim_score"],
                    "trust_score": c["trust_score"],
                    "biased_raw": c["biased_raw"],
                },
            })


        fused_sorted = sorted(fused, key=lambda x: x["final_score"], reverse=True)

        # log history
        self.history.append({
            "timestamp": time.time(),
            "query": query,
            "intent": intent,
            "num_local": len(local),
            "num_global": len(global_),
            "top_doc": fused_sorted[0]["doc_id"] if fused_sorted else None,
        })
        if len(self.history) > 200:
            self.history.pop(0)

        return fused_sorted

    # -------------------------------------------------------------------------
    # Feedback API
    # -------------------------------------------------------------------------
    def update_feedback(self, side: str, success: bool):
        """Online EMA feedback update for local/global success rates."""
        self.feedback_counts[side] += 1
        if success:
            self.success_counts[side] += 1
        if self.adaptive:
            self._apply_feedback_ema()

    def export_state(self) -> Dict[str, float]:
        """Export current weighting configuration."""
        return {
            "base_local": self.base_local,
            "base_global": self.base_global,
            "temperature": self.temperature,
            "ema_alpha": self.ema_alpha,
            "feedback_counts": dict(self.feedback_counts),
            "success_counts": dict(self.success_counts),
        }

    def import_state(self, state: Dict):
        """Restore weights from saved configuration."""
        self.base_local = float(state.get("base_local", self.base_local))
        self.base_global = float(state.get("base_global", self.base_global))
        self.temperature = float(state.get("temperature", self.temperature))
        self.ema_alpha = float(state.get("ema_alpha", self.ema_alpha))
        self.feedback_counts = Counter(state.get("feedback_counts", {}))
        self.success_counts = Counter(state.get("success_counts", {}))
        self._normalize_priors()

    # -------------------------------------------------------------------------
    # Internal Utilities
    # -------------------------------------------------------------------------
    def _normalize_priors(self):
        total = self.base_local + self.base_global
        if total <= 0:
            self.base_local, self.base_global = 0.5, 0.5
        else:
            self.base_local /= total
            self.base_global /= total

    def _minmax(self, arr: List[float]) -> List[float]:
        if not arr:
            return []
        a = np.array(arr, dtype=float)
        mn, mx = np.min(a), np.max(a)
        if mx - mn < 1e-9:
            return list(np.ones_like(a))
        return list((a - mn) / (mx - mn))

    def _temperature_softmax(self, vals: np.ndarray, temp: float = 1.0) -> np.ndarray:
        """Apply temperature-scaled softmax over array."""
        if vals.size == 0:
            return np.array([])
        vals = vals / max(temp, 1e-9)
        shift = np.max(vals)
        exp = np.exp(vals - shift)
        denom = np.sum(exp)
        if denom <= 0:
            return np.ones_like(vals) / len(vals)
        return exp / denom

    def _apply_feedback_ema(self):
        """EMA adaptation of base weights based on user feedback success rates."""
        for side in ("local", "global"):
            cnt = self.feedback_counts.get(side, 0)
            succ = self.success_counts.get(side, 0)
            if cnt <= 0:
                continue
            rate = succ / cnt
            if side == "local":
                self.base_local = (1 - self.ema_alpha) * self.base_local + self.ema_alpha * rate
            else:
                self.base_global = (1 - self.ema_alpha) * self.base_global + self.ema_alpha * rate
        self._normalize_priors()

# -------------------------------------------------------------------------
# Compatibility alias (for orchestrator imports)
# -------------------------------------------------------------------------
ScoreWeighterAdvanced = ScoreWeighter

# -------------------------------------------------------------------------
# CLI Test
# -------------------------------------------------------------------------
if __name__ == "__main__":
    logger.info("Testing unified ScoreWeighter...")
    weighter = ScoreWeighter()

    local_docs = [
        {"doc_id": "L1", "score": 0.9, "sim_score": 0.85, "trust_score": 0.9, "source": "local"},
        {"doc_id": "L2", "score": 0.6, "sim_score": 0.7, "trust_score": 0.8, "source": "local"},
    ]
    global_docs = [
        {"doc_id": "G1", "score": 0.8, "sim_score": 0.9, "trust_score": 0.7, "source": "global"},
        {"doc_id": "G2", "score": 0.5, "sim_score": 0.6, "trust_score": 0.6, "source": "global"},
    ]

    fused = weighter.fuse("How AI affects healthcare?", local_docs, global_docs, query_intent="factual")
    for f in fused:
        print(f"{f['side'].upper()} | {f['doc_id']} | weight={f['weight']:.3f} | source={f['source']}")
