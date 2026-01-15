# retrieval_qa/query_understanding/intent_classifier.py
"""
Intent Classifier
-----------------

Classifies user query intent using:
1) Deterministic rules (primary)
2) LLM fallback (only when ambiguous)

This module:
✅ produces intent + confidence
❌ does NOT plan retrieval
❌ does NOT touch embeddings
"""

from __future__ import annotations

from typing import Dict, Any, Optional
import math

try:
    from retrieval_qa.reasoning.local_llm import LocalLLM
except Exception:
    LocalLLM = None


class IntentClassifier:
    """
    Hybrid intent classifier: rules-first, LLM-fallback.
    """

    INTENT_KEYWORDS = {
        "FACTUAL": {"what", "define", "meaning", "explain"},
        "PROCEDURAL": {"how", "steps", "procedure", "build", "implement"},
        "PERSONAL": {"my", "mine", "resume", "notes", "project", "files"},
        "ANALYTICAL": {"compare", "difference", "vs", "better", "tradeoff"},
        "TEMPORAL": {"latest", "recent", "today", "news", "current"},
        "NAVIGATIONAL": {"find", "show", "open", "locate", "list"},
    }

    def __init__(
        self,
        llm: Optional[LocalLLM] = None,
        confidence_threshold: float = 0.65,
    ):
        self.llm = llm
        self.confidence_threshold = confidence_threshold

    # --------------------------------------------------
    # Public API
    # --------------------------------------------------

    def classify(self, parsed_query: Dict[str, Any]) -> Dict[str, Any]:
        """
        Args:
            parsed_query: output of QueryParser

        Returns:
            intent classification dict
        """
        tokens = parsed_query.get("tokens", [])
        text = parsed_query.get("normalized_query", "")

        # 1. Rule-based pass
        rule_intent, rule_conf = self._rule_based(tokens)

        if rule_conf >= self.confidence_threshold:
            return self._build_output(
                intent=rule_intent,
                confidence=rule_conf,
                rule_match=rule_intent,
                llm_used=False,
            )

        # 2. LLM fallback (only if available)
        if self.llm:
            llm_intent, llm_conf = self._llm_classify(text)
            return self._build_output(
                intent=llm_intent,
                confidence=llm_conf,
                rule_match=None,
                llm_used=True,
            )

        # 3. Safe fallback
        return self._build_output(
            intent="UNKNOWN",
            confidence=0.3,
            rule_match=None,
            llm_used=False,
        )

    # --------------------------------------------------
    # Rule-based classifier
    # --------------------------------------------------

    def _rule_based(self, tokens: list[str]) -> tuple[str, float]:
        if not tokens:
            return "UNKNOWN", 0.0

        scores = {}
        token_set = set(tokens)

        for intent, keywords in self.INTENT_KEYWORDS.items():
            overlap = token_set.intersection(keywords)
            if overlap:
                scores[intent] = len(overlap)

        if not scores:
            return "UNKNOWN", 0.2

        best_intent = max(scores, key=scores.get)
        confidence = min(1.0, 0.4 + math.log1p(scores[best_intent]) / 2)

        return best_intent, confidence

    # --------------------------------------------------
    # LLM-based classifier (bounded)
    # --------------------------------------------------

    def _llm_classify(self, text: str) -> tuple[str, float]:
        """
        Uses LLM ONLY to choose among fixed intent labels.
        """
        prompt = (
            "Classify the intent of the following user query.\n\n"
            "Choose ONE label from:\n"
            "FACTUAL, PROCEDURAL, PERSONAL, ANALYTICAL, TEMPORAL, NAVIGATIONAL, UNKNOWN\n\n"
            f"Query: {text}\n\n"
            "Return only the label."
        )

        try:
            out = self.llm.generate(prompt, max_new_tokens=5)
            label = out.get("text", "").strip().upper()
            if label not in self.INTENT_KEYWORDS and label != "UNKNOWN":
                label = "UNKNOWN"
            return label, 0.7
        except Exception:
            return "UNKNOWN", 0.4

    # --------------------------------------------------
    # Output builder
    # --------------------------------------------------

    def _build_output(
        self,
        intent: str,
        confidence: float,
        rule_match: Optional[str],
        llm_used: bool,
    ) -> Dict[str, Any]:
        return {
            "intent": intent,
            "confidence": round(float(confidence), 3),
            "signals": {
                "rule_match": rule_match,
                "llm_used": llm_used,
            },
        }


# --------------------------------------------------
# CLI test
# --------------------------------------------------

if __name__ == "__main__":
    from retrieval_qa.query_understanding.query_parser import QueryParser

    qp = QueryParser()
    ic = IntentClassifier()

    queries = [
        "What is attention mechanism?",
        "Show my resume",
        "Compare CNN vs Transformer",
        "latest AI news",
        "notes on federated learning",
    ]

    for q in queries:
        parsed = qp.parse(q)
        print("\nQuery:", q)
        print(ic.classify(parsed))
