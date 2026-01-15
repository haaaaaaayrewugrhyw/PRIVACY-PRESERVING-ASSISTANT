# retrieval_qa/retrieval/query_refiner.py
"""
Advanced Query Refinement Module
--------------------------------
Enhances and expands a user's original query for better retrieval coverage.

Key Features:
 - LLM-driven rephrasing and expansion
 - Heuristic intent detection (what/why/how, etc.)
 - Keyword extraction
 - Multi-hop refinement loop
 - Optional web-assisted expansion using DuckDuckGo
 - Adaptive feedback-based updates
 - Caching of repeated refinements
 - Compatible with Orchestrator (refine_for_orchestrator & expand_query)
"""

from __future__ import annotations
import re
import time
import random
import logging
from typing import List, Dict, Optional, Any
from functools import lru_cache

from retrieval_qa.utils.logger import get_logger

# -------------------------------------------------------------------------
# Optional dependencies
# -------------------------------------------------------------------------
try:
    import spacy
except ImportError:
    spacy = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from ddgs import DDGS

except ImportError:
    DDGS = None

# -------------------------------------------------------------------------
# Initialization
# -------------------------------------------------------------------------
logger = get_logger("retrieval_qa.retrieval.query_refiner")


class QueryRefiner:
    """
    QueryRefiner improves and expands user queries before retrieval.

    Features:
      - Cleans and normalizes queries
      - Detects query intent
      - Expands and paraphrases using LLM or heuristics
      - Multi-hop iterative refinement
      - Optional web-based expansion (DuckDuckGo)
      - Adaptive feedback integration
    """

    def __init__(
        self,
        llm_client: Optional[OpenAI] = None,
        refinement_depth: int = 2,
        enable_web_context: bool = True,
        max_tokens: int = 128,
        cache_enabled: bool = True,
    ):
        self.llm_client = llm_client
        self.refinement_depth = refinement_depth
        self.enable_web_context = enable_web_context
        self.max_tokens = max_tokens
        self.cache_enabled = cache_enabled

        # Initialize NLP
        if spacy:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except Exception:
                logger.warning("SpaCy model not found. Using blank English model.")
                self.nlp = spacy.blank("en")
        else:
            self.nlp = None

        # Intent classification keywords
        self.intent_keywords = {
            "factual": ["what", "who", "when", "where", "list", "define"],
            "analytical": ["why", "how", "explain", "analyze"],
            "comparative": ["compare", "difference", "vs", "versus", "better"],
            "reasoning": ["predict", "infer", "estimate", "should", "could"],
        }

        logger.info("QueryRefiner initialized successfully.")

    # -------------------------------------------------------------------------
    # Text Cleaning & Normalization
    # -------------------------------------------------------------------------
    def _clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"http\S+", "", text)
        text = re.sub(r"[^a-z0-9\s.,!?']", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _remove_stopwords(self, text: str) -> str:
        if not self.nlp:
            return text
        doc = self.nlp(text)
        tokens = [t.lemma_ for t in doc if not t.is_stop]
        return " ".join(tokens)

    # -------------------------------------------------------------------------
    # Intent Detection
    # -------------------------------------------------------------------------
    def _detect_intent(self, query: str) -> str:
        q = query.lower()
        for intent, keywords in self.intent_keywords.items():
            if any(kw in q for kw in keywords):
                return intent
        return "general"

    # -------------------------------------------------------------------------
    # LLM-based Refinement
    # -------------------------------------------------------------------------
    def _llm_refine(self, query: str, context_summary: Optional[str]) -> List[str]:
        """Use an LLM to expand or rephrase a query for better recall."""
        if not self.llm_client:
            return [
                f"{query} detailed explanation",
                f"{query} examples",
                f"what is {query}",
                f"{query} overview",
                f"{query} related concepts",
            ]

        try:
            system_prompt = (
                "You are a retrieval assistant. Rewrite or expand user queries "
                "to maximize search recall and relevance. Include paraphrases, synonyms, and related subtopics."
            )
            user_prompt = f"Original query: {query}\n\nContext: {context_summary or 'None'}\nGenerate 5 rephrasings."

            response = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=self.max_tokens,
            )

            text = response.choices[0].message.content.strip()
            expansions = [line.strip("-• ") for line in text.split("\n") if line.strip()]
            return expansions
        except Exception as e:
            logger.warning(f"LLM refinement failed: {e}")
            return [query]

    # -------------------------------------------------------------------------
    # Keyword Extraction
    # -------------------------------------------------------------------------
    def _extract_keywords(self, query: str, context_summary: Optional[str] = None) -> List[str]:
        """Extract simple tokens + LLM-aided keywords."""
        tokens = [t for t in query.lower().split() if len(t) > 3 and t.isalnum()]
        keywords = list(set(tokens))
        if not self.llm_client:
            return keywords

        try:
            prompt = (
                f"Extract 5-10 key concepts from the query '{query}'. "
                f"Use this context if relevant: {context_summary or 'None'}."
            )
            resp = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=64,
            )
            llm_keywords = resp.choices[0].message.content.split(",")
            keywords.extend([k.strip().lower() for k in llm_keywords if k.strip()])
        except Exception as e:
            logger.debug(f"Keyword extraction failed: {e}")
        return list(dict.fromkeys(keywords))

    # -------------------------------------------------------------------------
    # Web Expansion
    # -------------------------------------------------------------------------
    @lru_cache(maxsize=64)
    def _web_expand_query(self, query: str) -> List[str]:
        """Use DuckDuckGo to find related terms and phrases."""
        if not (self.enable_web_context and DDGS):
            return []

        try:
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=3):
                    title = r.get("title", "")
                    snippet = r.get("body", "")
                    results.append(title[:120])
                    results.append(snippet[:120])
            return [r for r in results if r.strip()]
        except Exception as e:
            logger.warning(f"Web expansion failed: {e}")
            return []

    # -------------------------------------------------------------------------
    # Context Summarization
    # -------------------------------------------------------------------------
    def _summarize_context(self, snippets: List[str]) -> str:
        """Concatenate short context snippets for grounding."""
        if not snippets:
            return ""
        joined = " ".join(snippets[:3])
        return joined[:500]

    # -------------------------------------------------------------------------
    # Core Refinement Flow
    # -------------------------------------------------------------------------
    def refine(self, query: str, context_snippets: Optional[List[str]] = None) -> Dict[str, Any]:
        """Generate refined queries, detect intent, extract keywords."""
        logger.info(f"Refining query: {query}")
        cleaned = self._clean_text(query)
        cleaned_no_stop = self._remove_stopwords(cleaned)
        intent = self._detect_intent(cleaned_no_stop)
        context_summary = self._summarize_context(context_snippets or [])

        expansions = self._llm_refine(cleaned_no_stop, context_summary)
        if self.enable_web_context:
            expansions += self._web_expand_query(cleaned_no_stop)

        # Multi-hop refinement
        for i in range(1, self.refinement_depth):
            hop_refinements = self._llm_refine(random.choice(expansions), context_summary)
            expansions.extend(hop_refinements)

        expansions = list(dict.fromkeys([q.strip() for q in expansions if q.strip()]))
        keywords = self._extract_keywords(query, context_summary)

        refined = {
            "base": query,
            "expanded": expansions,
            "keywords": keywords,
            "intent": intent,
        }

        logger.debug(f"Refinement output: {refined}")
        return refined

    # -------------------------------------------------------------------------
    # Feedback Integration
    # -------------------------------------------------------------------------
    def integrate_feedback(self, query: str, feedback: Dict[str, float]) -> str:
        """Modify query based on precision/recall feedback signals."""
        if not feedback:
            return query
        score = feedback.get("recall", 0.5) - feedback.get("precision", 0.5)
        if score > 0.2:
            refined = f"{query} additional related concepts"
        elif score < -0.2:
            refined = f"{query} focused definition"
        else:
            refined = f"{query} updated"
        return refined

    # -------------------------------------------------------------------------
    # Compatibility Layer for Orchestrator
    # -------------------------------------------------------------------------
    def _make_crux_query(self, original_query: str, intent: str) -> str:
        """
        Convert any messy expanded query into ONE clean, natural question.
        Preserves original question type (what/why/how/compare).
        """
        q = original_query.strip().lower()

        # Normalize question marks
        q = q.replace("??", "?").replace(" .", ".")

        # Remove repeated words like "linear algebra linear algebra"
        tokens = q.split()
        cleaned = []
        for t in tokens:
            if not cleaned or cleaned[-1] != t:
                cleaned.append(t)
        q = " ".join(cleaned)

        # RULE: keep first word (question type) & subject
        if q.startswith("what"):
            return f"What is {q[4:].strip(' ?')}".strip() + "?"
        if q.startswith("why"):
            return f"Why {q[3:].strip(' ?')}".strip() + "?"
        if q.startswith("how"):
            return f"How {q[3:].strip(' ?')}".strip() + "?"
        if q.startswith("when"):
            return f"When {q[4:].strip(' ?')}".strip() + "?"
        if q.startswith("where"):
            return f"Where {q[5:].strip(' ?')}".strip() + "?"
        if q.startswith("who"):
            return f"Who {q[3:].strip(' ?')}".strip() + "?"

        # If no question word — fallback
        return q.capitalize().strip("? ") + "?"

    def refine_for_orchestrator(self, query: str) -> Dict[str, Any]:
        """
        Returns output compatible with Orchestrator expectations.
        Includes 'query' and 'intent' fields.
        """
        refined = self.refine(query)
        # Generate a clean single-line crux query
        crux_query = self._make_crux_query(refined["base"], refined["intent"])

        return {
            "query": crux_query,
            "intent": refined["intent"],
            "expanded_variants": refined["expanded"],
            "keywords": refined["keywords"],
        }


    def expand_query(self, query: str, previous_answer: str) -> Dict[str, Any]:
        """
        Used in iterative refinement loop: expand based on last LLM answer.
        """
        combined_prompt = f"{query} {previous_answer}"
        refined = self.refine(combined_prompt)
        top_expanded = refined["expanded"][0] if refined["expanded"] else combined_prompt
        return {"query": top_expanded, "expanded": refined["expanded"]}


# -------------------------------------------------------------------------
# CLI / Manual Test
# -------------------------------------------------------------------------
if __name__ == "__main__":
    logger.info("Running standalone QueryRefiner test...")
    refiner = QueryRefiner(enable_web_context=False)
    result = refiner.refine("Quantum computing future applications")
    print("\n=== Refined Queries ===")
    for q in result["expanded"]:
        print("-", q)
    print("\nIntent:", result["intent"])
    print("Keywords:", result["keywords"])
