# retrieval_qa/query_understanding/query_parser.py
"""
Query Parser
------------

Responsibility:
- Take raw user input
- Normalize text safely
- Extract shallow, explicit constraints
- Produce a deterministic parsed representation

This module:
❌ does NOT decide intent
❌ does NOT decide local/global
❌ does NOT use LLMs
✅ is purely rule-based and explainable
"""

from __future__ import annotations

import re
import string
from typing import Dict, Any, List, Optional


class QueryParser:
    """
    Deterministic query parser.

    Output is intentionally shallow and stable.
    Downstream modules (intent classifier, planner) make decisions.
    """

    QUESTION_WORDS = {
        "what", "why", "how", "when", "where", "who", "which"
    }

    COMMAND_VERBS = {
        "show", "list", "find", "open", "summarize", "explain", "compare"
    }

    FILE_TYPES = {
        "pdf", "doc", "docx", "ppt", "pptx", "xls", "xlsx", "csv", "txt"
    }

    SOURCE_HINTS = {
        "local": {"my", "mine", "personal", "drive", "folder", "files"},
        "global": {"web", "internet", "online", "latest", "news"}
    }

    TIME_PATTERNS = [
        r"\b(today|yesterday|tomorrow)\b",
        r"\blast\s+\d+\s+(days|weeks|months|years)\b",
        r"\b\d{4}\b"
    ]

    def parse(self, query: str) -> Dict[str, Any]:
        """
        Main entrypoint.

        Args:
            query: raw user query

        Returns:
            structured, deterministic parse dict
        """
        original = query or ""
        normalized = self._normalize(original)
        tokens = self._tokenize(normalized)

        filters = {
            "time": self._extract_time(normalized),
            "source": self._extract_source_hint(tokens),
            "file_type": self._extract_file_type(tokens),
            "location": self._extract_location(normalized),
        }

        flags = {
            "is_question": self._is_question(tokens),
            "is_command": self._is_command(tokens),
            "is_lookup": self._is_lookup(tokens),
        }

        return {
            "original_query": original,
            "normalized_query": normalized,
            "tokens": tokens,
            "filters": filters,
            "flags": flags,
        }

    # ------------------------------------------------------------------
    # Normalization & tokenization
    # ------------------------------------------------------------------

    def _normalize(self, text: str) -> str:
        text = text.strip().lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\s+", " ", text)
        return text

    def _tokenize(self, text: str) -> List[str]:
        if not text:
            return []
        return text.split(" ")

    # ------------------------------------------------------------------
    # Flag detectors
    # ------------------------------------------------------------------

    def _is_question(self, tokens: List[str]) -> bool:
        if not tokens:
            return False
        return tokens[0] in self.QUESTION_WORDS

    def _is_command(self, tokens: List[str]) -> bool:
        if not tokens:
            return False
        return tokens[0] in self.COMMAND_VERBS

    def _is_lookup(self, tokens: List[str]) -> bool:
        """
        Lookup = short noun-heavy queries:
        e.g. "project roadmap", "transformer attention"
        """
        if not tokens:
            return False
        return len(tokens) <= 5 and not self._is_question(tokens)

    # ------------------------------------------------------------------
    # Filter extractors
    # ------------------------------------------------------------------

    def _extract_time(self, text: str) -> Optional[str]:
        for pat in self.TIME_PATTERNS:
            m = re.search(pat, text)
            if m:
                return m.group(0)
        return None

    def _extract_source_hint(self, tokens: List[str]) -> Optional[str]:
        token_set = set(tokens)
        for src, hints in self.SOURCE_HINTS.items():
            if token_set.intersection(hints):
                return src
        return None

    def _extract_file_type(self, tokens: List[str]) -> Optional[str]:
        for t in tokens:
            if t in self.FILE_TYPES:
                return t
        return None

    def _extract_location(self, text: str) -> Optional[str]:
        """
        Very conservative location extraction.
        Example: 'in folder reports', 'from drive resume'
        """
        m = re.search(r"\b(in|from)\s+(folder|drive)\s+(\w+)", text)
        if m:
            return m.group(3)
        return None


# ----------------------------------------------------------------------
# CLI test
# ----------------------------------------------------------------------

if __name__ == "__main__":
    qp = QueryParser()
    tests = [
        "Show my pdf files from last year",
        "What is attention mechanism?",
        "latest news on ai",
        "resume harishit kumawat",
    ]
    for q in tests:
        print("\nQuery:", q)
        print(qp.parse(q))
