# retrieval_qa/fusion/merger.py
"""
Merger module (Final Version)
-----------------------------
Combine local (C1) and global (C2) retrieved documents into a single merged
context prompt for the reasoning LLM. Responsibilities:

- Take lists of docs with computed 'weight' fields (from Weighter)
- Accept aggregate weights (w_local, w_global)
- Respect a token budget (MAX_CONTEXT_TOKENS)
- Provide several merging strategies:
    * weighted_round_robin
    * top_k_by_weight
    * greedy_until_budget
- Add provenance markers for each snippet (source, url, score)
- Support compact provenance mode for iterative cycles
- Provide utility to build final LLM prompt with instruction template
- Include helper to summarize used context for next reasoning pass
- Use tiktoken if available for accurate token counting; otherwise fallback to char heuristics
"""

from __future__ import annotations

import math
import logging
from typing import List, Dict, Any, Optional, Tuple

from retrieval_qa.utils.logger import get_logger
from retrieval_qa.config.settings import config as rq_config

LOGGER = get_logger("retrieval_qa.fusion.merger")

# token counting: try to use tiktoken for accurate counts, else fallback
try:
    import tiktoken
    TIK_TOKENIZER_AVAILABLE = True
except Exception:
    tiktoken = None
    TIK_TOKENIZER_AVAILABLE = False

# default token per character heuristic
CHARS_PER_TOKEN = 4.0

# default formatting templates (can be overridden)
DEFAULT_SECTION_HEADER = "=== {title} (source: {source}, score: {score:.3f}) ==="
DEFAULT_SNIPPET_TEMPLATE = "{snippet}"
DEFAULT_PROVENANCE_LINE = "Source: {url}"
COMPACT_PROVENANCE_LINE = "[{source}]({url})"

# default merge params
DEFAULT_MAX_TOKENS = int(
    getattr(rq_config, "MAX_CONTEXT_TOKENS", getattr(rq_config, "max_context_tokens", 2048))
) if hasattr(rq_config, "MAX_CONTEXT_TOKENS") or hasattr(rq_config, "max_context_tokens") else 2048


class Merger:
    """
    Merger class to produce merged context string.

    Args:
        tokenizer_name: optional name for tiktoken encoding (e.g., 'cl100k_base')
        max_tokens: total token budget for merged context (default from settings)
        min_tokens_per_doc: minimum tokens per doc when doing weighted selection
        compact_mode: whether to use compact provenance (shortened source markers)
    """

    def __init__(
        self,
        tokenizer_name: Optional[str] = None,
        max_tokens: Optional[int] = None,
        min_tokens_per_doc: int = 20,
        compact_mode: bool = False,
    ):
        self.logger = LOGGER
        self.tokenizer_name = tokenizer_name or getattr(rq_config, "TOKENIZER_NAME", None)
        self.max_tokens = int(max_tokens or getattr(rq_config, "MAX_CONTEXT_TOKENS", DEFAULT_MAX_TOKENS))
        self.min_tokens_per_doc = int(min_tokens_per_doc)
        self.compact_mode = compact_mode
        self._init_tokenizer()

    # -------------------------
    # Tokenizer setup
    # -------------------------
    def _init_tokenizer(self):
        self.tokenizer = None
        if TIK_TOKENIZER_AVAILABLE:
            try:
                enc_name = self.tokenizer_name or "cl100k_base"
                self.tokenizer = tiktoken.get_encoding(enc_name)
                self.logger.info("Merger: tiktoken encoding initialized (%s)", enc_name)
            except Exception as e:
                self.logger.warning("Merger: failed to init tiktoken encoding: %s. Falling back to char heuristics.", e)
                self.tokenizer = None
        else:
            self.logger.debug("tiktoken not available; using char heuristics for token counts.")

    # -------------------------
    # Token utilities
    # -------------------------
    def count_tokens(self, text: str) -> int:
        """Return token count for a string using tokenizer if available, else approximate."""
        if not text:
            return 0
        if self.tokenizer:
            try:
                return len(self.tokenizer.encode(text))
            except Exception:
                pass
        return max(1, int(len(text) / CHARS_PER_TOKEN))

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to max_tokens using tokenizer if available."""
        if not text or max_tokens <= 0:
            return ""
        if self.tokenizer:
            try:
                toks = self.tokenizer.encode(text)
                return self.tokenizer.decode(toks[:max_tokens])
            except Exception:
                pass
        approx_chars = int(max_tokens * CHARS_PER_TOKEN)
        return text[:approx_chars]

    # -------------------------
    # Core merge strategies
    # -------------------------
    def weighted_round_robin(
        self,
        local_docs: List[Dict[str, Any]],
        global_docs: List[Dict[str, Any]],
        w_local: float,
        w_global: float,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Interleave local and global docs according to aggregate weights
        using a weighted round-robin selection until token budget is hit.
        """
        max_tokens = max_tokens or self.max_tokens
        merged_parts: List[str] = []
        used_docs: List[Dict[str, Any]] = []

        local_sorted = sorted(local_docs, key=lambda d: d.get("weight", 0.0), reverse=True)
        global_sorted = sorted(global_docs, key=lambda d: d.get("weight", 0.0), reverse=True)

        local_budget = int(max_tokens * float(w_local))
        global_budget = max_tokens - local_budget
        tokens_used = 0
        l_idx, g_idx = 0, 0

        prov_template = COMPACT_PROVENANCE_LINE if self.compact_mode else DEFAULT_PROVENANCE_LINE

        def append_doc(doc, budget_side_tokens_remaining) -> int:
            nonlocal tokens_used
            snippet = (doc.get("summary") or doc.get("snippet") or doc.get("content") or "")
            prov_tokens = self.count_tokens(prov_template.format(source=doc.get("source", "unknown"), url=doc.get("url", "")))
            allowed = max(self.min_tokens_per_doc, budget_side_tokens_remaining - prov_tokens)
            if allowed <= 0:
                return 0
            t_snip = self.truncate_to_tokens(snippet, allowed)
            header = DEFAULT_SECTION_HEADER.format(
                title=(doc.get("title") or "Document"),
                source=doc.get("source", "unknown"),
                score=doc.get("weight", 0.0),
            )
            prov = prov_template.format(source=doc.get("source", "unknown"), url=doc.get("url", ""))
            part = f"{header}\n{t_snip}\n{prov}\n"
            part_tokens = self.count_tokens(part)

            if tokens_used + part_tokens > max_tokens:
                available = max_tokens - tokens_used
                if available <= 0:
                    return 0
                t_snip2 = self.truncate_to_tokens(
                    t_snip, max(1, available - self.count_tokens(header) - prov_tokens - 2)
                )
                part = f"{header}\n{t_snip2}\n{prov}\n"
                part_tokens = self.count_tokens(part)
                if tokens_used + part_tokens > max_tokens:
                    return 0

            merged_parts.append(part)
            tokens_used += part_tokens
            used_docs.append({**doc, "included_tokens": part_tokens})
            return part_tokens

        while tokens_used < max_tokens and (l_idx < len(local_sorted) or g_idx < len(global_sorted)):
            pick_local = local_budget >= global_budget if (local_budget > 0 and global_budget > 0) else (local_budget > 0)
            if pick_local and l_idx < len(local_sorted):
                doc = local_sorted[l_idx]
                consumed = append_doc(doc, local_budget)
                local_budget -= consumed
                l_idx += 1
            elif g_idx < len(global_sorted):
                doc = global_sorted[g_idx]
                consumed = append_doc(doc, global_budget)
                global_budget -= consumed
                g_idx += 1
            else:
                break
            if consumed == 0:
                break

        return "\n".join(merged_parts), used_docs

    def top_k_by_weight(
        self,
        local_docs: List[Dict[str, Any]],
        global_docs: List[Dict[str, Any]],
        w_local: float,
        w_global: float,
        max_tokens: Optional[int] = None,
        k_local: Optional[int] = None,
        k_global: Optional[int] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Simple top-k merge per context, balancing token allocation."""
        max_tokens = max_tokens or self.max_tokens
        k_local = k_local or max(1, int(len(local_docs) * w_local)) if local_docs else 0
        k_global = k_global or max(1, int(len(global_docs) * w_global)) if global_docs else 0

        local_top = sorted(local_docs, key=lambda d: d.get("weight", 0.0), reverse=True)[:k_local]
        global_top = sorted(global_docs, key=lambda d: d.get("weight", 0.0), reverse=True)[:k_global]

        merged_parts, used_docs = [], []
        tokens_used = 0
        local_budget = int(max_tokens * w_local)
        global_budget = max_tokens - local_budget

        prov_template = COMPACT_PROVENANCE_LINE if self.compact_mode else DEFAULT_PROVENANCE_LINE

        for group, docs, budget, src in [
            ("local", local_top, local_budget, "local"),
            ("global", global_top, global_budget, "global"),
        ]:
            for doc in docs:
                snippet = (doc.get("summary") or doc.get("snippet") or doc.get("content") or "")
                header = DEFAULT_SECTION_HEADER.format(
                    title=(doc.get("title") or "Document"),
                    source=src,
                    score=doc.get("weight", 0.0),
                )
                prov = prov_template.format(source=src, url=doc.get("url", ""))
                allowed_tokens = max(10, int(budget / max(1, len(docs))))
                t_snip = self.truncate_to_tokens(snippet, allowed_tokens)
                part = f"{header}\n{t_snip}\n{prov}\n"
                part_tokens = self.count_tokens(part)
                if tokens_used + part_tokens > max_tokens:
                    remaining = max_tokens - tokens_used
                    if remaining <= 0:
                        break
                    t_snip2 = self.truncate_to_tokens(
                        t_snip, max(1, remaining - self.count_tokens(header) - self.count_tokens(prov) - 2)
                    )
                    part = f"{header}\n{t_snip2}\n{prov}\n"
                    part_tokens = self.count_tokens(part)
                    if tokens_used + part_tokens > max_tokens:
                        break
                merged_parts.append(part)
                tokens_used += part_tokens
                used_docs.append({**doc, "included_tokens": part_tokens})
            if tokens_used >= max_tokens:
                break

        return "\n".join(merged_parts), used_docs

    def greedy_until_budget(
        self,
        local_docs: List[Dict[str, Any]],
        global_docs: List[Dict[str, Any]],
        w_local: float,
        w_global: float,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Greedy fill by descending doc weight until token limit reached."""
        max_tokens = max_tokens or self.max_tokens
        merged_parts, used_docs = [], []
        tokens_used = 0
        candidates = [*[{**d, "context_type": "local"} for d in local_docs], *[{**d, "context_type": "global"} for d in global_docs]]
        candidates.sort(key=lambda x: x.get("weight", 0.0), reverse=True)
        prov_template = COMPACT_PROVENANCE_LINE if self.compact_mode else DEFAULT_PROVENANCE_LINE

        for doc in candidates:
            snippet = (doc.get("summary") or doc.get("snippet") or doc.get("content") or "")
            header = DEFAULT_SECTION_HEADER.format(
                title=(doc.get("title") or "Document"),
                source=doc.get("source", doc.get("context_type", "unknown")),
                score=doc.get("weight", 0.0),
            )
            prov = prov_template.format(source=doc.get("source", "unknown"), url=doc.get("url", ""))
            allowed = max(self.min_tokens_per_doc, int((max_tokens - tokens_used) * doc.get("weight", 0.1)))
            t_snip = self.truncate_to_tokens(snippet, allowed)
            part = f"{header}\n{t_snip}\n{prov}\n"
            part_tokens = self.count_tokens(part)
            if tokens_used + part_tokens > max_tokens:
                remaining = max_tokens - tokens_used
                if remaining <= 0:
                    break
                t_snip2 = self.truncate_to_tokens(
                    t_snip, max(1, remaining - self.count_tokens(header) - self.count_tokens(prov) - 2)
                )
                part = f"{header}\n{t_snip2}\n{prov}\n"
                part_tokens = self.count_tokens(part)
                if tokens_used + part_tokens > max_tokens:
                    continue
            merged_parts.append(part)
            tokens_used += part_tokens
            used_docs.append({**doc, "included_tokens": part_tokens})
            if tokens_used >= max_tokens:
                break

        return "\n".join(merged_parts), used_docs

    # -------------------------
    # Prompt Construction
    # -------------------------
    def build_prompt(
        self,
        user_query: str,
        merged_context: Any = "",
        system_instructions: Optional[Union[str, list, dict]] = None,
        include_query_in_context: bool = True,
        trailing_instructions: Optional[Union[str, list, dict]] = None,
        max_prompt_tokens: Optional[int] = None,
        intent: Optional[str] = None,
        **kwargs,
    ) -> str:
        """
        🔒 Robust prompt builder — safe for all pipelines, models, and data types.

        ✅ Features:
        - Handles any input type: str, list, dict, None
        - Gracefully truncates to fit model token limits
        - Logs truncation and edge cases instead of crashing
        - Works with or without intent
        - Prevents `.strip()` / length / sequence errors
        - Adds safeguard for overly large sequences
        """

        # Helper: normalize any type into a clean text block
        def normalize_text(x):
            try:
                if x is None:
                    return ""
                if isinstance(x, list):
                    return "\n".join(str(i).strip() for i in x if i)
                if isinstance(x, dict):
                    return "\n".join(f"{k}: {v}" for k, v in x.items())
                if isinstance(x, (int, float)):
                    return str(x)
                if not isinstance(x, str):
                    return str(x)
                return x
            except Exception as e:
                self.logger.warning(f"normalize_text failed: {e}")
                return str(x) if x else ""

        # Normalize all parts
        user_query = normalize_text(user_query)
        merged_context = normalize_text(merged_context)
        system_instructions = normalize_text(system_instructions)
        trailing_instructions = normalize_text(trailing_instructions)

        # Ensure prompt token budget is respected
        max_prompt_tokens = max_prompt_tokens or getattr(self, "max_tokens", 1024) + 512

        parts = []

        # Add all structured sections
        if system_instructions.strip():
            parts.append(system_instructions.strip())

        if intent:
            parts.append(f"Intent: {normalize_text(intent)}")

        if merged_context.strip():
            parts.append(f"Context:\n{merged_context.strip()}")

        if include_query_in_context:
            parts.append(f"User Query:\n{user_query.strip()}")

        if trailing_instructions.strip():
            parts.append(trailing_instructions.strip())

        # Combine into one final prompt
        prompt = "\n\n".join(parts).strip()

        # Safety: truncate if too long for model
        try:
            total_tokens = self.count_tokens(prompt) if hasattr(self, "count_tokens") else len(prompt.split())
            if total_tokens > max_prompt_tokens:
                excess = total_tokens - max_prompt_tokens
                ctx_tokens = self.count_tokens(merged_context) if hasattr(self, "count_tokens") else len(merged_context.split())
                new_ctx_tokens = max(1, ctx_tokens - excess - 5)

                # Truncate context safely
                if hasattr(self, "truncate_to_tokens"):
                    new_ctx = self.truncate_to_tokens(merged_context, new_ctx_tokens)
                else:
                    new_ctx = " ".join(merged_context.split()[:new_ctx_tokens])

                # Rebuild shortened prompt
                parts = []
                if system_instructions.strip():
                    parts.append(system_instructions.strip())
                if intent:
                    parts.append(f"Intent: {intent.strip()}")
                parts.append(f"Context:\n{new_ctx.strip()}")
                if include_query_in_context:
                    parts.append(f"User Query:\n{user_query.strip()}")
                if trailing_instructions.strip():
                    parts.append(trailing_instructions.strip())

                prompt = "\n\n".join(parts)
                self.logger.debug(f"Prompt truncated ({total_tokens} → {max_prompt_tokens} tokens)")
        except Exception as e:
            self.logger.warning(f"Token truncation failed: {e}")
            # Fallback hard truncate by character length
            prompt = prompt[:8192]

        # Final failsafe: avoid overlength or malformed input
        if len(prompt) > 12000:
            self.logger.warning("Prompt length exceeded 12000 chars, trimming.")
            prompt = prompt[:12000]

        return prompt.strip()




    # -------------------------
    # Merge Selector
    # -------------------------
    def merge_contexts(
        self,
        local_docs: List[Dict[str, Any]],
        global_docs: List[Dict[str, Any]],
        w_local: float,
        w_global: float,
        strategy: str = "weighted_round_robin",
        max_tokens: Optional[int] = None,
        **strategy_kwargs,
    ) -> Dict[str, Any]:
        """Convenience wrapper for merging contexts and returning metadata."""
        if strategy not in ("weighted_round_robin", "top_k_by_weight", "greedy_until_budget"):
            self.logger.warning("Unknown merge strategy '%s', defaulting to greedy_until_budget", strategy)
            strategy = "greedy_until_budget"

        max_tokens = max_tokens or self.max_tokens
        if strategy == "weighted_round_robin":
            merged_text, used_docs = self.weighted_round_robin(local_docs, global_docs, w_local, w_global, max_tokens)
        elif strategy == "top_k_by_weight":
            merged_text, used_docs = self.top_k_by_weight(local_docs, global_docs, w_local, w_global, max_tokens, **strategy_kwargs)
        else:
            merged_text, used_docs = self.greedy_until_budget(local_docs, global_docs, w_local, w_global, max_tokens)

        return {
            "merged_text": merged_text,
            "used_documents": used_docs,
            "strategy": strategy,
            "tokens_used": self.count_tokens(merged_text),
            "max_tokens": max_tokens,
        }

    # -------------------------
    # New: Context summarizer for iterative refinement
    # -------------------------
    def context_summary(self, used_docs: List[Dict[str, Any]], max_sentences: int = 3) -> str:
        """
        Create a concise meta-summary of merged context for query refinement.
        Useful for passing to QueryRefiner.expand_query() during iterative reasoning.
        """
        if not used_docs:
            return ""
        snippets = []
        for d in used_docs[:max_sentences]:
            title = d.get("title", "Document")
            snippet = (d.get("summary") or d.get("snippet") or "")[:150]
            snippets.append(f"{title}: {snippet}")
        return " ".join(snippets)


# -------------------------
# CLI Test
# -------------------------
if __name__ == "__main__":
    LOGGER.info("Running standalone test for Merger...")
    merger = Merger(compact_mode=True)
    dummy_local = [
        {"title": "Local Doc 1", "snippet": "User project notes...", "source": "local", "url": "file://local1", "weight": 0.8},
    ]
    dummy_global = [
        {"title": "Web Doc 1", "snippet": "Research on AI privacy...", "source": "global", "url": "https://ai.org", "weight": 0.9},
    ]
    result = merger.merge_contexts(dummy_local, dummy_global, 0.5, 0.5)
    print(result["merged_text"])
    print("\nSummary for next round:\n", merger.context_summary(result["used_documents"]))
