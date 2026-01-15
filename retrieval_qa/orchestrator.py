# retrieval_qa/orchestrator.py
"""
Orchestrator for Sequential + Weighted + Iterative pipeline.

Responsibilities:
 - Accept queries and drive the full retrieval + fusion + reasoning flow.
 - Coordinate: QueryRefiner -> LocalRetriever -> GlobalRetriever -> WeighterAdapter ->
                ScoreWeighterAdvanced -> Merger -> LocalLLM
 - Support iterative refinement loop with configurable thresholds
 - Return structured answer with provenance and timings

This version adds a MiniSummarizer (uses google/flan-t5-base) which is invoked
ONLY when the merged context exceeds token budget (option B requested).

The rest of functionality, variable names and flow are preserved.
"""

from __future__ import annotations

import time
import logging
from typing import Optional, Dict, Any, List, Tuple

# local project imports (assumes these modules will exist in the retrieval_qa package)
from retrieval_qa.config.settings import config as rq_config
from retrieval_qa.utils.logger import get_logger

# retrieval modules
from retrieval_qa.retrieval.query_refiner import QueryRefiner  # must be available
from retrieval_qa.retrieval.local_retriever import LocalRetriever  # must be available
from retrieval_qa.retrieval.global_retriever import GlobalRetrieverFinal  # provided earlier

# fusion modules
from retrieval_qa.fusion.weighter_adapter import WeighterAdapter
from retrieval_qa.fusion.weighter import ScoreWeighterAdvanced

# merger - attempt to import if implemented; fallback to inline builder
try:
    from retrieval_qa.fusion.merger import Merger
    MERGER_AVAILABLE = True
except Exception:
    Merger = None
    MERGER_AVAILABLE = False

# reasoning
from retrieval_qa.reasoning.local_llm import LocalLLM  # generated earlier

LOGGER = get_logger("retrieval_qa.orchestrator")

# -------------------------
# Mini-summarizer helper (invoked only when context too large)
# -------------------------
class MiniSummarizer:
    """
    Lightweight summarizer wrapper using transformers pipeline (google/flan-t5-base)
    Falls back to simple heuristic trimming when transformers not available.

    Methods:
        summarize(text, max_tokens) -> str
    """

    def __init__(self, model_name: str = "google/flan-t5-base"):
        self.model_name = model_name
        self.pipeline = None
        self.tokenizer = None
        try:
            from transformers import pipeline, AutoTokenizer
            self.pipeline = pipeline("summarization", model=self.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            LOGGER.info("MiniSummarizer: transformers pipeline initialized (%s)", self.model_name)
        except Exception as e:
            self.pipeline = None
            self.tokenizer = None
            LOGGER.warning("MiniSummarizer: transformers not available or failed to init: %s", e)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self.tokenizer:
            try:
                return len(self.tokenizer.encode(text))
            except Exception:
                pass
        # fallback heuristic
        return max(1, int(len(text) / 4.0))

    def summarize(self, text: str, target_tokens: int = 200) -> str:
        """
        Summarize `text` to approximately `target_tokens` tokens.
        If pipeline unavailable, use heuristic chunking + top-N extraction.
        """
        if not text:
            return ""
        # If pipeline is available, ask it to summarize
        if self.pipeline:
            # estimate desired summary length in words via tokens -> words heuristic
            try:
                # transformers summarizer wants max_length in tokens (model tokens) and min_length
                max_len = max(20, int(target_tokens * 0.9))
                min_len = max(10, int(target_tokens * 0.25))
                out = self.pipeline(text, max_length=max_len, min_length=min_len, truncation=True)
                if isinstance(out, list) and len(out) > 0 and isinstance(out[0], dict):
                    return out[0].get("summary_text", "").strip()
            except Exception as e:
                LOGGER.warning("MiniSummarizer.transformers summarization failed: %s", e)
        # fallback summarizer: extract first sentences/clauses prioritized by length
        # simple heuristic: keep important lines (first N lines trimmed) until under budget
        # break text into sentences by newline or period
        parts = []
        # prefer paragraph/sentence segments
        for chunk in text.split("\n\n"):
            chunk = chunk.strip()
            if not chunk:
                continue
            parts.append(chunk)
        if not parts:
            parts = [text[:2000]]
        summary = " ".join(parts)
        # greedy truncate by approximate chars
        approx_chars = int(target_tokens * 4.0)
        if len(summary) > approx_chars:
            summary = summary[:approx_chars]
            # ensure we end at sentence boundary if possible
            last_period = summary.rfind('.')
            if last_period > 50:
                summary = summary[: last_period + 1]
        return summary.strip()


class Orchestrator:
    """
    Orchestrator class that controls the full pipeline.

    Key configuration is read from retrieval_qa.config.settings (rq_config).

    Important methods:
      - run_query(query, max_iters=2, use_global=True, top_k_local=None)
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}
        # components
        self.query_refiner = QueryRefiner(cfg.get("query_refiner", {}))
        self.local_retriever = LocalRetriever(**cfg.get("local_retriever", {}))

        self.global_retriever = GlobalRetrieverFinal(**cfg.get("global_retriever", {}))

        self.adapter = WeighterAdapter()
        # Score weighter advanced: init with defaults or config
        sw_cfg = cfg.get("weighter", {})
        base_local = sw_cfg.get("base_local", getattr(rq_config, "LOCAL_WEIGHT", 0.7) if hasattr(rq_config, "LOCAL_WEIGHT") else 0.7)
        base_global = sw_cfg.get("base_global", getattr(rq_config, "GLOBAL_WEIGHT", 0.3) if hasattr(rq_config, "GLOBAL_WEIGHT") else 0.3)
        self.weighter = ScoreWeighterAdvanced(base_local=base_local, base_global=base_global, **sw_cfg)

        # Merger / prompt builder
        if MERGER_AVAILABLE:
            self.merger = Merger(cfg.get("merger", {}))
        else:
            self.merger = None  # will use inline prompt builder

        # Local LLM
        self.local_llm = LocalLLM(cfg.get("local_llm", {}))

        # Mini-summarizer (for context compression when needed)
        self.mini_summarizer = MiniSummarizer(cfg.get("mini_summarizer_model", "google/flan-t5-base"))

        # orchestration params
        self.top_k_local = int(cfg.get("top_k_local", getattr(rq_config, "TOP_K_LOCAL", 5)))
        self.top_k_global = int(cfg.get("top_k_global", getattr(rq_config, "TOP_K_GLOBAL", 3)))
        self.max_iters = int(cfg.get("max_iters", getattr(rq_config, "ENABLE_REFINE_LOOP", True) and 2 or 1))
        self.refine_threshold = float(cfg.get("refine_threshold", getattr(rq_config, "REFINE_THRESHOLD", 0.75)))
        # maximum context tokens desired for model (configurable)
        self.max_context_tokens = int(cfg.get("max_context_tokens", getattr(rq_config, "MAX_CONTEXT_TOKENS", 2048)))
        # Safety: compressed target (we will try to keep under this when model smaller)
        self.compressed_target_tokens = int(cfg.get("compressed_target_tokens", min(500, self.max_context_tokens)))

        LOGGER.info("Orchestrator initialized | local_llm_backend=%s", self.local_llm.backend_name())

    # -------------------------
    # Tracing helper
    # -------------------------
    def _trace(self, trace, title, data=None):
        if not trace:
            return
        print("\n" + "=" * 70)
        print(f"🟦  {title}")
        print("=" * 70)
        if data is not None:
            if isinstance(data, (dict, list)):
                import pprint
                pprint.pprint(data, width=120)
            else:
                print(data)

    # -------------------------
    # Compression utilities
    # -------------------------
    def _count_tokens(self, text: str) -> int:
        # Prefer merger's tokenizer if available
        try:
            if self.merger and hasattr(self.merger, "count_tokens"):
                return self.merger.count_tokens(text)
        except Exception:
            pass
        # fallback to mini summarizer tokenizer
        try:
            return self.mini_summarizer.count_tokens(text)
        except Exception:
            return max(1, int(len(text) / 4.0))

    def _compress_docs_to_token_limit(self, local_docs: List[Dict[str, Any]], global_docs: List[Dict[str, Any]], token_limit: int) -> Dict[str, Any]:
        """
        Attempt to produce a merged context (text) that fits within token_limit.

        Strategy (option B - only compress when needed):
          1) Try Merger.merge_contexts() with token_limit (if Merger available)
          2) If merged > token_limit, produce a concise summary using MiniSummarizer to compressed_target_tokens
          3) Return merged_text and used_documents (best-effort list)
        """
        # 1) if Merger available, ask it to merge with given token budget
        if self.merger:
            try:
                merge_out = self.merger.merge_contexts(local_docs, global_docs, w_local=0.7, w_global=0.3, max_tokens=token_limit)
                merged_text = merge_out.get("merged_text", "")
                tokens_used = merge_out.get("tokens_used", self._count_tokens(merged_text))
                if tokens_used <= token_limit:
                    return {"merged_text": merged_text, "used_documents": merge_out.get("used_documents", []), "tokens_used": tokens_used}
                # otherwise fallthrough to summarization
            except Exception as e:
                LOGGER.warning("Merger.merge_contexts failed in compression step: %s", e)

        # 2) fallback: create a long context from top docs and summarize
        # gather top snippets (prefer summary, then snippet, then content)
        pieces = []
        used_docs = []
        for d in (local_docs + global_docs):
            txt = (d.get("summary") or d.get("snippet") or d.get("content") or "").strip()
            if not txt:
                continue
            # give small header to keep provenance
            header = f"{d.get('title','Document')} (source={d.get('source','unknown')}, score={d.get('weight', d.get('score',0.0)):.3f})"
            pieces.append(f"{header}\n{txt}\n")
            used_docs.append(d)
            # stop collecting when pieces long enough
            if sum(len(p) for p in pieces) > 20000:
                break
        long_context = "\n\n".join(pieces)
        # if already under token limit, return
        tokens_long = self._count_tokens(long_context)
        if tokens_long <= token_limit:
            return {"merged_text": long_context, "used_documents": used_docs, "tokens_used": tokens_long}

        # 3) Summarize to compressed_target_tokens (user chose option B)
        target = min(self.compressed_target_tokens, token_limit)
        try:
            summary = self.mini_summarizer.summarize(long_context, target_tokens=target)
        except Exception as e:
            LOGGER.warning("Mini summarizer failed: %s", e)
            # last-resort: aggressive character truncation
            approx_chars = int(target * 4.0)
            summary = long_context[:approx_chars]

        tokens_summary = self._count_tokens(summary)
        LOGGER.info("Context compressed: %d -> %d tokens (target %d)", tokens_long, tokens_summary, target)
        return {"merged_text": summary, "used_documents": used_docs, "tokens_used": tokens_summary}

    # -------------------------
    # High-level API
    # -------------------------
    def run_query(
        self,
        query: str,
        max_iters: Optional[int] = None,
        use_global: bool = True,
        top_k_local: Optional[int] = None,
        top_k_global: Optional[int] = None,
        intent_hint: Optional[str] = None,
        trace: bool = False,
    ) -> Dict[str, Any]:
        """
        Run the full pipeline for a user query and return structured response.

        Returns:
          {
            "query": query,
            "final_answer": "...",
            "drafts": [ ... ],
            "provenance": { "local": [...], "global": [...] },
            "timings": {...},
            "meta": {...}
          }
        """
        t0 = time.time()
        max_iters = self.max_iters if max_iters is None else max_iters
        top_k_local = top_k_local or self.top_k_local
        top_k_global = top_k_global or self.top_k_global

        # Stage 0: query refinement/sanitization
        refined = self.query_refiner.refine(query) if self.query_refiner else {"query": query, "intent": intent_hint or "general"}
        self._trace(trace, "STEP 1: Query Refinement", refined)

        refined_query = refined.get("query", query)
        intent = refined.get("intent", intent_hint or "general")

        # Stage 1: local retrieval
        local_start = time.time()
        local_raw = self.local_retriever.retrieve(refined_query, top_k=top_k_local)
        self._trace(trace, "STEP 2: Local Retrieval (raw results)", local_raw)

        local_end = time.time()

        # Stage 2: global retrieval (if enabled)
        global_start = time.time()
        global_out = {}
        if use_global:
            try:
                global_out = self.global_retriever.retrieve(
                    refined_query,
                    num_results=top_k_global,
                    deep=True,
                    summarize=True
                )

                # --- SAFE handling for ALL possible return formats ---
                if isinstance(global_out, dict):
                    global_docs = global_out.get("documents", []) or []
                elif isinstance(global_out, list):
                    # Some versions return list of docs directly
                    global_docs = global_out
                else:
                    LOGGER.warning("Global retriever returned unknown type: %s", type(global_out))
                    global_docs = []

            except Exception as e:
                LOGGER.exception("Global retrieval failed: %s", e)
                global_docs = []
        else:
            global_docs = []
        self._trace(trace, "STEP 3: Global Retrieval (raw documents)", global_docs)

        global_end = time.time()
        # Ensure doc_id & text exist in both sets
        for d in local_raw:
            d.setdefault("doc_id", d.get("doc_id") or d.get("id") or d.get("title"))
            d.setdefault("text", d.get("full_text") or d.get("text") or "")
            d.setdefault("snippet", d.get("snippet") or d.get("text")[:300])

        for d in global_docs:
            d.setdefault("doc_id", d.get("doc_id") or d.get("id") or d.get("title"))
            d.setdefault("text", d.get("summary") or d.get("snippet") or "")
            d.setdefault("snippet", d.get("snippet") or d.get("summary", "")[:300])

        # Normalize retriever outputs via adapter
        local_norm, global_norm = self.adapter.combine_retriever_outputs(local_raw, global_docs)
        self._trace(trace, "STEP 4: Normalized Local/Global Outputs", {
            "local_norm": local_norm[:5],
            "global_norm": global_norm[:5],
        })

        # Iterative loop variables
        drafts = []
        provenance = {"local": local_norm, "global": global_norm}
        last_answer = None
        run_metadata = {
            "refined_query": refined_query,
            "intent": intent,
            "timings": {},
            "iters": 0,
        }

        # Iteration loop
        for iter_i in range(max_iters):
            run_metadata["iters"] = iter_i + 1
            LOGGER.info("Orchestrator iteration %d for query: %s", iter_i + 1, refined_query)

            # Weigh & fuse
            fused = self.weighter.fuse(refined_query, local_norm, global_norm, query_intent=intent)
            self._trace(trace, "STEP 5: Fusion Weights (Top 10 fused docs)", fused[:10])

            # Build merged context / prompt — ensure token budget for the model
            # Use configured max_context_tokens; compress only if exceeds
            token_budget = self.max_context_tokens
            # prefer smaller target if user configured
            compress_target = min(self.compressed_target_tokens, token_budget)

            # Attempt to produce merged context that fits within token_budget
            compress_out = self._compress_docs_to_token_limit(local_norm, global_norm, token_budget)
            merged_context = compress_out.get("merged_text", "")
            tokens_used = compress_out.get("tokens_used", self._count_tokens(merged_context))
            used_docs = compress_out.get("used_documents", [])

            # If tokens still exceed budget, aggressively truncate by summarizing to compress_target
            if tokens_used > token_budget:
                LOGGER.warning("Tokens used (%d) exceed model budget (%d). Summarizing to target %d.", tokens_used, token_budget, compress_target)
                merged_context = self.mini_summarizer.summarize(merged_context, target_tokens=compress_target)
                tokens_used = self._count_tokens(merged_context)

            # Now build prompt using merger.build_prompt if available, else fallback inline
            if MERGER_AVAILABLE and self.merger:
                try:
                    prompt = self.merger.build_prompt(refined_query, merged_context, system_instructions=None, include_query_in_context=True, trailing_instructions=None, max_prompt_tokens=token_budget, intent=intent)
                except Exception as e:
                    LOGGER.warning("Merger.build_prompt failed; falling back to inline builder: %s", e)
                    prompt = None
            else:
                prompt = None

            if not prompt:
                # Inline builder: keep under token budget heuristics
                sys_inst = (
                    "You are a helpful, privacy-conscious assistant specialized in information retrieval. "
                    "Explain concepts clearly in simple language that anyone can understand. "
                    "Use information from the local context first when relevant, and supplement it with global sources if needed. "
                    "Cite the sources briefly (for example, 'according to source X'). "
                    "If something is unclear or not found, politely mention that you are unsure rather than guessing."
                )

                parts = [f"SYSTEM: {sys_inst}", f"USER QUERY: {query}", f"REFINED QUERY: {refined_query}", "----"]
                parts.append("MERGED CONTEXT:")
                parts.append(merged_context)
                parts.append("----")
                parts.append("Instructions: Answer concisely, mention which local/global sources you used when making factual claims. If a claim relies on user data, mark it as personal.")
                prompt = "\n\n".join(parts)

            # Safety: final prompt truncation by tokens if needed (very rare now)
            if self._count_tokens(prompt) > token_budget + 100:
                # produce a short summary of merged_context and rebuild prompt
                short_ctx = self.mini_summarizer.summarize(merged_context, target_tokens=compress_target)
                prompt = "\n\n".join([f"SYSTEM: {sys_inst}", f"USER QUERY: {query}", f"REFINED QUERY: {refined_query}", "MERGED CONTEXT:", short_ctx, "Instructions: Answer concisely."])

            self._trace(trace, "STEP 6: Prompt Sent to Local LLM (preview)", prompt[:1200])

            # Call LLM
            gen_start = time.time()
            try:
                gen_out = self.local_llm.generate(prompt, max_new_tokens=self.local_llm.default_gen_kwargs.get("max_new_tokens"))
            except Exception as e:
                LOGGER.exception("LLM generation failed: %s", e)
                raise

            gen_end = time.time()
            answer_text = gen_out.get("text", "").strip()

            tokens_in = gen_out.get("tokens_in")
            tokens_out = gen_out.get("tokens_out")

            # Score confidence (approx)
            confidence = self.local_llm.score_text(prompt, answer_text)
            self._trace(trace, "STEP 7: Local LLM Output", {
                "answer_preview": answer_text[:800],
                "confidence": confidence,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
            })

            # Collect draft
            draft = {
                "iteration": iter_i + 1,
                "answer": answer_text,
                "confidence": float(confidence),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "gen_latency_s": round(gen_end - gen_start, 3),
                "fused_top": fused[: min(5, len(fused))],
            }
            drafts.append(draft)
            last_answer = answer_text

            LOGGER.info("Iteration %d done | tokens_in=%s tokens_out=%s confidence=%.3f", iter_i + 1, tokens_in, tokens_out, confidence)

            # Decide whether to refine further
            should_refine = False

            if iter_i + 1 < max_iters:

                # Only refine if confidence is low AND answer length < 200 chars
                if confidence < self.refine_threshold and len(answer_text) < 200:

                    # protect against garbage queries
                    new_refined = None

                    if hasattr(self.query_refiner, "expand_query"):
                        try:
                            refine_hint = self.query_refiner.expand_query(refined_query, last_answer)

                            if refine_hint:
                                candidate = refine_hint.get("query", "").strip()

                                # reject dangerous / malformed queries
                                if (
                                    3 < len(candidate) < 120
                                    and not any(x in candidate for x in ["{", "}", "'", "[", "]", ":"])
                                ):
                                    new_refined = candidate
                                else:
                                    LOGGER.warning("Refinement rejected due to malformed query: %s", candidate)

                        except Exception as e:
                            LOGGER.warning("Query expansion failed: %s", e)

                    if new_refined:
                        refined_query = new_refined
                        LOGGER.info("✔ Accepted refined query: %s", refined_query)

                        # run new retrieval
                        local_norm = self.adapter.normalize_docs(
                            self.local_retriever.retrieve(refined_query, top_k=top_k_local), "local"
                        )

                        if use_global:
                            try:
                                global_out = self.global_retriever.retrieve(
                                    refined_query,
                                    num_results=top_k_global,
                                    deep=True,
                                    summarize=True
                                )
                                global_docs = global_out.get("documents", [])
                            except:
                                global_docs = []

                            global_norm = self.adapter.normalize_docs(global_docs, "global")

                        should_refine = True
            self._trace(
                trace,
                f"STEP 8: Iteration {iter_i+1} Refinement Decision",
                {
                    "should_refine": should_refine,
                    "confidence": confidence,
                    "threshold": self.refine_threshold,
                },
            )
            if not should_refine:
                break


        # Final result composition
        total_t = time.time() - t0
        run_metadata["timings"] = {
            "total_s": round(total_t, 3),
            "local_retrieval_s": round(local_end - local_start, 3),
            "global_retrieval_s": round(global_end - global_start, 3),
        }

        result = {
            "query": query,
            "refined_query": refined_query,
            "intent": intent,
            "final_answer": last_answer,
            "drafts": drafts,
            "provenance": provenance,
            "meta": run_metadata,
        }
        result = self._ensure_text_answer(result, fused)
        self._trace(trace, "FINAL STEP: Final Answer", result.get("final_answer"))
        self._trace(trace, "FINAL STEP: Provenance", result.get("provenance"))

        return result

    def _ensure_text_answer(self, result: Dict[str, Any], fused: List[Dict]) -> Dict[str, Any]:
        """
        Guarantee a readable text answer even if the model fails or returns structured output.
        Synthesizes a natural summary from fused docs if necessary.
        """
        answer = result.get("final_answer", "")
        if (not answer or not isinstance(answer, str) or len(answer.strip()) < 20 or "doc_id" in answer[:50].lower()):

            try:
                # Create readable natural fallback
                top_docs = fused[:3]
                summaries = []
                for d in top_docs:
                    title = d.get("title", "").strip()
                    summary = d.get("summary") or d.get("snippet") or ""
                    url = d.get("url", "")
                    text = f"• {title}: {summary.strip()}"
                    if url:
                        text += f" (Source: {url})"
                    summaries.append(text)

                # Join into coherent paragraph
                fallback_text = "Here’s a summary based on the top retrieved documents:\n\n" + "\n".join(summaries)
                result["final_answer"] = fallback_text.strip()
                result.setdefault("meta", {})["fallback_summarized"] = True
            except Exception as e:
                LOGGER.warning("Fallback summarization failed: %s", e)
                result["final_answer"] = "Summary not available. See provenance for sources."
        return result


# -------------------------
# CLI Test
# -------------------------
if __name__ == "__main__":
    import argparse, pprint

    parser = argparse.ArgumentParser()
    parser.add_argument("--query", "-q", required=False, help="Query to retrieve")
    args = parser.parse_args()

    orch = Orchestrator({})
    q = args.query or "What is this project about?"
    out = orch.run_query(q, trace=True)
    pprint.pprint(out)
