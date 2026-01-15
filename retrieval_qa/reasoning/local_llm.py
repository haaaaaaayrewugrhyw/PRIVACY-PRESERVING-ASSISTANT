# retrieval_qa/reasoning/local_llm.py
"""
Local LLM adapter / reasoning layer

Responsibilities:
- Load a local HuggingFace model (preferred: Mistral-7B-Instruct)
- Fallback to HuggingFace Inference API or OpenAI if local model not available
- Provide generation, refinement, and optional streaming interfaces
- Provide token accounting (tiktoken if available)
- Return structured outputs: text, tokens_in, tokens_out, latency, model_meta, provenance hints

Design choices:
- For local inference we use `transformers` + device_map="auto" when available.
- For remote inference we support HuggingFace Hub Inference API (via `huggingface_hub`) and OpenAI ChatCompletions as fallbacks.
- Generation parameters are configurable and default to safe values (temperature=0.0 for factual responses).
"""

from __future__ import annotations

import time
import math
import logging
from typing import Optional, Dict, Any, Generator, Union

# Basic imports
import os

# Optional token counters
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except Exception:
    tiktoken = None
    TIKTOKEN_AVAILABLE = False

# Optional local transformers / accelerate
try:
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        pipeline,
        GenerationConfig,
    )
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

# Optional HuggingFace Hub
try:
    from huggingface_hub import InferenceApi
    HF_HUB_AVAILABLE = True
except Exception:
    InferenceApi = None
    HF_HUB_AVAILABLE = False

# Optional OpenAI fallback
try:
    import openai
    OPENAI_AVAILABLE = True
except Exception:
    openai = None
    OPENAI_AVAILABLE = False

# Local config + logger
from retrieval_qa.config.settings import config as rq_config
from retrieval_qa.utils.logger import get_logger

LOGGER = get_logger("retrieval_qa.reasoning.local_llm")


# -----------------------
# Token accounting utils
# -----------------------
CHARS_PER_TOKEN = 4.0  # fallback heuristic

def count_tokens_text(text: str, model_name: Optional[str] = None) -> int:
    """
    Return approximate token count. Uses tiktoken if available,
    otherwise falls back to a character heuristic.
    """
    if not text:
        return 0
    if TIKTOKEN_AVAILABLE:
        try:
            # choose encoding based on model_name if given, else use cl100k_base
            enc_name = "cl100k_base"
            enc = tiktoken.get_encoding(enc_name)
            toks = enc.encode(text)
            return len(toks)
        except Exception:
            # fallback to naive
            pass
    return max(1, int(len(text) / CHARS_PER_TOKEN))


# -----------------------
# Exceptions
# -----------------------
class LocalLLMError(Exception):
    """Base exception for local llm issues."""

class ModelNotAvailable(LocalLLMError):
    """Raised when no model backend is usable."""


# -----------------------
# LocalLLM wrapper
# -----------------------
class LocalLLM:
    """
    Wrapper for local / hybrid LLM inference.

    Behavior:
      - Attempts to load a local HF model (AutoModelForCausalLM) if TRANSFORMERS_AVAILABLE.
      - If local load fails, and HF_HUB_AVAILABLE + HF_MODEL (from config) present, uses InferenceApi.
      - If OpenAI configured and desired, can use OpenAI Chat completions as fallback.

    Config (via retrieval_qa.config.settings.config):
      - model_name (str): primary model identifier (e.g., "mistralai/Mistral-7B-Instruct-v0.2")
      - device (str): "cpu" or "cuda" or "auto"
      - use_hf_hub (bool): allow remote HF inference
      - use_openai_fallback (bool): allow OpenAI fallback
      - hf_hub_token: token for huggingface hub (env var HF_HUB_TOKEN recommended)
      - openai_key: (env var OPENAI_API_KEY)
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}
        # try to read from config object safely
        try:
            model_name_cfg = getattr(rq_config.model, "llm", None)
            default_model = model_name_cfg.model_name if model_name_cfg and hasattr(model_name_cfg, "model_name") else getattr(rq_config, "LOCAL_LLM_MODEL", None)
        except Exception:
            default_model = None

        self.model_name = cfg.get("model_name", default_model or cfg.get("model_name", "mistralai/Mistral-7B-Instruct-v0.2"))
        self.device = cfg.get("device", getattr(rq_config.model.llm, "device", "auto") if hasattr(rq_config, "model") else "auto")
        self.use_hf_hub = bool(cfg.get("use_hf_hub", getattr(rq_config, "USE_HF_HUB", False)))
        self.use_openai_fallback = bool(cfg.get("use_openai_fallback", getattr(rq_config, "USE_OPENAI_FALLBACK", False)))

        # generation defaults
        self.default_gen_kwargs = dict(
            max_new_tokens=int(cfg.get("max_new_tokens", getattr(rq_config, "MAX_GENERATION_TOKENS", 512))),
            temperature=float(cfg.get("temperature", getattr(rq_config, "DEFAULT_TEMPERATURE", 0.0))),
            top_p=float(cfg.get("top_p", getattr(rq_config, "DEFAULT_TOP_P", 0.95))),
            do_sample=bool(cfg.get("do_sample", False)),
            repetition_penalty=float(cfg.get("repetition_penalty", 1.0)),
        )

        # runtime handles
        self._tokenizer = None
        self._model = None
        self._hf_infer = None
        self._model_loaded_backend = None  # "local", "hf_hub", "openai"

        # attempt initialization
        self._init_backend()

    # -----------------------
    # Backend initialization
    # -----------------------
    def _init_backend(self):
        """
        Try backends in order:
        1. Local transformers (CAUSAL or SEQ2SEQ auto-detect)
        2. HuggingFace Hub InferenceApi (if allowed)
        3. OpenAI (if allowed)
        """
        # 1) Local transformers
        if TRANSFORMERS_AVAILABLE:
            try:
                LOGGER.info("Attempting to load local model `%s` via transformers...", self.model_name)
                from transformers import (
                    AutoTokenizer,
                    AutoModelForCausalLM,
                    AutoModelForSeq2SeqLM
                )

                # --- Detect model family ---
                model_name_lower = self.model_name.lower()
                is_seq2seq = any(x in model_name_lower for x in ["t5", "bart", "pegasus", "mbart"])

                # --- Load tokenizer ---
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)

                # --- Load model ---
                if is_seq2seq:
                    LOGGER.info(f"Detected Seq2Seq model type for: {self.model_name}")
                    self._model = AutoModelForSeq2SeqLM.from_pretrained(
                        self.model_name,
                        device_map="auto" if self.device in ("auto", "cuda") else None,
                        trust_remote_code=True
                    )
                else:
                    LOGGER.info(f"Detected Causal LM model type for: {self.model_name}")
                    self._model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        device_map="auto" if self.device in ("auto", "cuda") else None,
                        torch_dtype=None,
                        trust_remote_code=True
                    )

                self._model_loaded_backend = "local"
                LOGGER.info("✅ Local model loaded successfully (`%s`). Backend=local", self.model_name)
                return

            except Exception as e:
                LOGGER.warning("Local model load failed: %s", e)

        # 2) HuggingFace Hub Fallback
        if self.use_hf_hub and HF_HUB_AVAILABLE:
            try:
                hf_token = os.environ.get("HF_HUB_TOKEN")
                LOGGER.info("Initializing HuggingFace Hub InferenceApi for model=%s", self.model_name)
                self._hf_infer = InferenceApi(repo_id=self.model_name, token=hf_token)
                self._model_loaded_backend = "hf_hub"
                LOGGER.info("Using HF Hub Inference backend.")
                return
            except Exception as e:
                LOGGER.warning("HF Hub initialization failed: %s", e)

        # 3) OpenAI Fallback
        if self.use_openai_fallback and OPENAI_AVAILABLE:
            try:
                key = os.environ.get("OPENAI_API_KEY")
                if key:
                    openai.api_key = key
                    self._model_loaded_backend = "openai"
                    LOGGER.info("OpenAI fallback enabled (key found).")
                    return
            except Exception:
                LOGGER.warning("OpenAI fallback not configured or not available.")

        # If none loaded
        LOGGER.error("No LLM backend successfully initialized (local/hf_hub/openai). Raise ModelNotAvailable.")
        raise ModelNotAvailable("No LLM backend available. Install transformers or enable HF/ OpenAI fallbacks.")

    # -----------------------
    # Helpers
    # -----------------------
    def _ensure_local_tokenizer(self):
        if self._tokenizer is None:
            if TRANSFORMERS_AVAILABLE and self._model_loaded_backend == "local":
                try:
                    self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
                except Exception as e:
                    LOGGER.warning("Failed to init tokenizer: %s", e)

    def backend_name(self) -> str:
        return self._model_loaded_backend

    # -----------------------
    # Generation (synchronous)
    # -----------------------
    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        do_sample: Optional[bool] = None,
        return_full: bool = False,
        stop_sequences: Optional[list] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Generate text for a given prompt.

        Returns:
          {
            "text": "<generated text>",
            "model": "<model_name or backend>",
            "tokens_in": int,
            "tokens_out": int,
            "latency_s": float,
            "meta": {...}
          }
        """
        gkw = dict(self.default_gen_kwargs)
        if max_new_tokens is not None:
            gkw["max_new_tokens"] = int(max_new_tokens)
        if temperature is not None:
            gkw["temperature"] = float(temperature)
        if top_p is not None:
            gkw["top_p"] = float(top_p)
        if do_sample is not None:
            gkw["do_sample"] = bool(do_sample)

        start = time.time()
        tokens_in = count_tokens_text(prompt, model_name=self.model_name)

        if self._model_loaded_backend == "local" and self._model is not None:
            # Local transformers generation
            try:
                # ensure tokenizer
                self._ensure_local_tokenizer()
                gen_config = GenerationConfig(**gkw)
                inputs = self._tokenizer(prompt, return_tensors="pt")
                # move inputs to model device if available
                try:
                    import torch
                    device = next(self._model.parameters()).device
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                except Exception:
                    pass
                outputs = self._model.generate(**inputs, generation_config=gen_config)
                text = self._tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
                tokens_out = count_tokens_text(text, model_name=self.model_name)
                latency = time.time() - start
                meta = {"backend": "local", "model_name": self.model_name}
                LOGGER.debug("Local generation done (tokens_in=%d, tokens_out=%d, t=%.3fs)", tokens_in, tokens_out, latency)
                return {
                    "text": text,
                    "model": self.model_name,
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "latency_s": latency,
                    "meta": meta,
                }
            except Exception as e:
                LOGGER.exception("Local generation failed: %s", e)
                # fall through to other backends if configured

        if self._model_loaded_backend == "hf_hub" and self._hf_infer is not None:
            # Use HuggingFace Inference API
            try:
                # map gkw to inference api parameters
                params = {
                    "max_new_tokens": gkw.get("max_new_tokens"),
                    "temperature": gkw.get("temperature"),
                    "top_p": gkw.get("top_p"),
                    "do_sample": gkw.get("do_sample"),
                }
                if stop_sequences:
                    params["stop"] = stop_sequences
                resp = self._hf_infer(inputs=prompt, parameters=params)
                # response can vary by model type; try to extract text
                if isinstance(resp, dict) and "error" in resp:
                    raise RuntimeError(f"HF Inference error: {resp.get('error')}")
                if isinstance(resp, dict) and "generated_text" in resp:
                    text_out = resp["generated_text"]
                elif isinstance(resp, str):
                    text_out = resp
                else:
                    # try robust extraction
                    text_out = str(resp)
                tokens_out = count_tokens_text(text_out, model_name=self.model_name)
                latency = time.time() - start
                meta = {"backend": "hf_hub", "model_name": self.model_name}
                return {
                    "text": text_out,
                    "model": self.model_name,
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "latency_s": latency,
                    "meta": meta,
                }
            except Exception as e:
                LOGGER.exception("HF Hub generation failed: %s", e)

        if self._model_loaded_backend == "openai" and OPENAI_AVAILABLE:
            # OpenAI ChatCompletion fallback (note: prompt must be adapted)
            try:
                max_tokens_ = gkw.get("max_new_tokens", 256)
                # Simple ChatCompletion wrapper: send prompt as user content
                resp = openai.ChatCompletion.create(
                    model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                    messages=[{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": prompt}],
                    temperature=gkw.get("temperature", 0.0),
                    max_tokens=max_tokens_,
                )
                choices = resp.get("choices", [])
                text_out = choices[0].get("message", {}).get("content") if choices else ""
                tokens_out = count_tokens_text(text_out, model_name="openai")
                latency = time.time() - start
                meta = {"backend": "openai", "model_name": os.environ.get("OPENAI_MODEL", "openai")}
                return {
                    "text": text_out,
                    "model": meta["model_name"],
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "latency_s": latency,
                    "meta": meta,
                }
            except Exception as e:
                LOGGER.exception("OpenAI fallback generation failed: %s", e)

        # If no backend succeeded
        raise ModelNotAvailable("No LLM backend produced an output.")

    # -----------------------
    # Refinement helper
    # -----------------------
    def generate_refine(
        self,
        prompt: str,
        previous_answer: str,
        refine_instructions: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Run a refinement pass where the LLM is given the previous answer and asked to
        improve, correct, or add provenance. Returns same structured dict as generate().

        Prompt pattern:
            System instructions (if any)
            Context: <merged_context>
            User Query: <query>
            Previous Answer: <previous_answer>
            Refine Instructions: <refine_instructions>
        """
        # compose refine prompt
        parts = []
        system = kwargs.pop("system_instructions", None)
        if system:
            parts.append(system)
        parts.append("Previous answer (to refine):\n" + previous_answer.strip())
        if refine_instructions:
            parts.append("Refinement instructions:\n" + refine_instructions.strip())
        parts.append("Context and query:\n" + prompt)
        refine_prompt = "\n\n".join(parts)
        # call generate
        return self.generate(refine_prompt, max_new_tokens=max_new_tokens, **kwargs)

    # -----------------------
    # Optional streaming generator (best-effort)
    # -----------------------
    def stream_generate(
        self,
        prompt: str,
        **gen_kwargs,
    ) -> Generator[str, None, Dict[str, Any]]:
        """
        Yield tokens progressively if backend supports streaming.
        For local transformers, streaming isn't trivial; we emulate by chunked decoding if possible.
        For HF Hub and OpenAI, their SDKs have streaming APIs (not used here to keep dependency surface smaller).

        Yields token chunks (strings). At the end returns final metadata dict (in generator return).
        """
        # Best-effort: for backends without streaming, just yield final text once
        out = self.generate(prompt, **gen_kwargs)
        text = out.get("text", "")
        yield text
        return out

    # -----------------------
    # Scoring / confidence approx
    # -----------------------
    def score_text(self, prompt: str, candidate: str) -> float:
        """
        Approximate confidence of candidate given prompt.
        For local transformer backend we can attempt to compute token log-probabilities,
        but that requires model.forward with labels. For simplicity we compute:
          - token-length normalized heuristic
          - optionally negative repetition penalty
        Returns a float in [0,1] (higher == more confident)
        """
        # Simple heuristic: shorter answers with fewer special tokens and more overlap with prompt are scored higher.
        try:
            tokens_c = count_tokens_text(candidate, model_name=self.model_name)
            tokens_p = count_tokens_text(prompt, model_name=self.model_name)
            # overlap heuristic (fraction of candidate tokens present in prompt words)
            overlap = 0.0
            try:
                pwords = set(prompt.lower().split())
                cwords = set(candidate.lower().split())
                overlap = len(pwords.intersection(cwords)) / max(1, len(cwords))
            except Exception:
                overlap = 0.0
            # base score
            score = 0.5 * min(1.0, 1.0 / (1 + math.log1p(tokens_c))) + 0.5 * min(1.0, overlap * 2.0)
            return float(max(0.0, min(1.0, score)))
        except Exception:
            return 0.0

