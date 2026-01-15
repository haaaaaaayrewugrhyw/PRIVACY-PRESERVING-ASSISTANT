# retrieval_qa/query_understanding/ambiguity_detector.py
"""
Ambiguity Detector
------------------

Detects whether a user query is ambiguous, underspecified,
or missing critical constraints.

This module:
✅ flags ambiguity
✅ explains why
❌ does NOT rewrite queries
❌ does NOT ask clarifying questions
"""

from __future__ import annotations

from typing import Dict, Any, List
import re

try:
    from retrieval_qa.reasoning.local_llm import LocalLLM
except Exception:
    LocalLLM = None


class AmbiguityDetector:
    """
    Rule-first ambiguity detector with optional LLM fallback.
    """

    # Common vague terms
    VAGUE_TERMS = {
        "this", "that", "it", "something", "anything",
        "stuff", "things", "details", "more", "info"
    }

    # Broad single-word technical terms
    BROAD_TERMS = {
        "ai", "ml", "dl", "transformer", "attention",
        "project", "system", "model"
    }

    # Constraint-less adjectives
    UNSPECIFIED_QUALIFIERS = {
        "best", "better", "optimal", "improve", "optimize",
        "fast", "efficient", "good"
    }

    def __init__(
        self,
        llm: LocalLLM | None = None,
        llm_threshold: float = 0.75,
    ):
        self.llm = llm
        self.llm_threshold = llm_threshold

    # --------------------------------------------------
    # Public API
    # --------------------------------------------------
    def _is_gibberish(self, tokens: list[str]) -> bool:
        if not tokens:
            return True
        # heuristic: no token longer than 2 chars appears in common vocab
        vowels = set("aeiou")
        vowel_ratio = sum(
            sum(1 for c in t if c in vowels) / max(1, len(t))
            for t in tokens
        ) / len(tokens)
        return vowel_ratio < 0.25
    def detect(self, parsed_query: Dict[str, Any]) -> Dict[str, Any]:
        """
        Args:
            parsed_query: output from QueryParser

        Returns:
            ambiguity analysis dict
        """
        tokens = parsed_query.get("tokens", [])
        raw_query = parsed_query.get("original_query", "")


        ambiguity_types: List[str] = []
        score = 0.0

        # 1. Referential ambiguity
        if self._has_referential_ambiguity(tokens):
            ambiguity_types.append("referential")
            score += 0.35

        # 2. Scope ambiguity
        if self._has_scope_ambiguity(tokens):
            ambiguity_types.append("scope")
            score += 0.3

        # 3. Constraint ambiguity
        if self._has_constraint_ambiguity(tokens):
            ambiguity_types.append("constraint")
            score += 0.25
        if self._is_gibberish(tokens):
            ambiguity_types.append("structural")
            score = max(score, 0.6)

        # 4. Structural ambiguity (very short queries)
        if 0 < len(tokens) <= 2:
            ambiguity_types.append("structural")
            score += 0.2

        score = min(1.0, score)

        # LLM fallback only if score is borderline
        if (
            self.llm
            and score >= 0.4
            and score <= self.llm_threshold
        ):
            llm_score, llm_types = self._llm_assess(raw_query)
            score = max(score, llm_score)
            ambiguity_types = list(set(ambiguity_types + llm_types))

        return {
            "is_ambiguous": bool(ambiguity_types),
            "ambiguity_score": round(score, 3),
            "types": ambiguity_types,
            "explanation": self._build_explanation(ambiguity_types),
        }

    # --------------------------------------------------
    # Heuristic checks
    # --------------------------------------------------

    def _has_referential_ambiguity(self, tokens: List[str]) -> bool:
        return any(tok in self.VAGUE_TERMS for tok in tokens)

    def _has_scope_ambiguity(self, tokens: List[str]) -> bool:
        return len(tokens) == 1 and tokens[0] in self.BROAD_TERMS

    def _has_constraint_ambiguity(self, tokens: List[str]) -> bool:
        return any(tok in self.UNSPECIFIED_QUALIFIERS for tok in tokens)

    # --------------------------------------------------
    # LLM fallback (bounded)
    # --------------------------------------------------

    def _llm_assess(self, query: str) -> tuple[float, List[str]]:
        prompt = (
            "Analyze whether the following query is ambiguous.\n\n"
            "If ambiguous, identify types from:\n"
            "referential, scope, constraint, structural\n\n"
            f"Query: {query}\n\n"
            "Respond as:\n"
            "score: <0.0-1.0>\n"
            "types: <comma-separated list>"
        )

        try:
            out = self.llm.generate(prompt, max_new_tokens=40)
            text = out.get("text", "").lower()

            score_match = re.search(r"score\s*:\s*([0-9.]+)", text)
            types_match = re.search(r"types\s*:\s*(.+)", text)

            score = float(score_match.group(1)) if score_match else 0.5
            types = (
                [t.strip() for t in types_match.group(1).split(",")]
                if types_match else []
            )

            valid_types = {"referential", "scope", "constraint", "structural"}
            types = [t for t in types if t in valid_types]

            return min(1.0, score), types
        except Exception:
            return 0.5, []

    # --------------------------------------------------
    # Explanation builder
    # --------------------------------------------------

    def _build_explanation(self, types: List[str]) -> str:
        if not types:
            return "Query appears sufficiently specific."

        mapping = {
            "referential": "uses vague references without context",
            "scope": "is too broad and lacks focus",
            "constraint": "does not specify evaluation criteria",
            "structural": "is too short to infer intent",
        }

        reasons = [mapping.get(t, t) for t in types]
        return "Query may be ambiguous because it " + "; ".join(reasons) + "."


# --------------------------------------------------
# CLI test
# --------------------------------------------------

if __name__ == "__main__":
    from retrieval_qa.query_understanding.query_parser import QueryParser

    qp = QueryParser()
    detector = AmbiguityDetector()

    tests = [
        "Explain this",
        "Transformer",
        "Improve performance",
        "Show my resume",
        "How does attention work?",
    ]

    for q in tests:
        parsed = qp.parse(q)
        print("\nQuery:", q)
        print(detector.detect(parsed))
