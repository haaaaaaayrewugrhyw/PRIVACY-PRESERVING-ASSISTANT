"""
retrieval_qa/controller.py

Controller layer sitting above the Orchestrator.

Responsibilities:
 - Initialize the Orchestrator and supporting components
 - Provide simple public APIs:
     - warmup(): pre-load models & retrievers
     - health_check(): quick readiness check
     - process_query(query, **opts): run pipeline and return structured response
     - run_batch(queries, **opts): run multiple queries sequentially (useful for tests)
 - Basic error handling, logging, timing, and graceful shutdown hooks.

This file intentionally avoids heavy concurrency to stay simple and easy to test.
"""

from __future__ import annotations

import time
import logging
import traceback
from typing import Optional, Dict, Any, List

from retrieval_qa.orchestrator import Orchestrator
from retrieval_qa.utils.logger import get_logger
from retrieval_qa.config.settings import config as rq_config

LOGGER = get_logger("retrieval_qa.controller")


class ControllerError(Exception):
    """Base controller-level exception."""


class Controller:
    """
    High-level Controller that wraps the Orchestrator and exposes safe entrypoints.
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        """
        Args:
            cfg: optional dict overriding defaults for orchestrator and controller behavior
        """
        self.cfg = cfg or {}
        self._orchestrator_cfg = self.cfg.get("orchestrator", {})
        self.orchestrator = None
        self._initialized = False
        self._last_warmup_ts = None

        # read a few runtime options from config for controller behavior
        self.default_timeout_s = int(self.cfg.get("default_timeout_s", getattr(rq_config, "DEFAULT_TIMEOUT_S", 60)))
        self.max_batch_size = int(self.cfg.get("max_batch_size", 16))

        LOGGER.info("Controller created (timeout=%ss, max_batch=%d)", self.default_timeout_s, self.max_batch_size)

    # -------------------------
    # Lifecycle / warmup
    # -------------------------
    def init_orchestrator(self) -> None:
        """Instantiate the Orchestrator (deferred to allow Controller init quickly)."""
        if self.orchestrator is not None:
            LOGGER.debug("Orchestrator already initialized.")
            return
        try:
            LOGGER.info("Initializing Orchestrator with config: %s", self._orchestrator_cfg)
            self.orchestrator = Orchestrator(self._orchestrator_cfg)
            self._initialized = True
        except Exception as e:
            LOGGER.exception("Failed to initialize Orchestrator: %s", e)
            raise ControllerError("Orchestrator initialization failed") from e

    def warmup(self, force: bool = False) -> Dict[str, Any]:
        """
        Warm up models & retrievers by instantiating orchestrator and optionally
        performing light test queries to load weights/cache.

        Args:
            force: if True, re-run warmup even if previously warmed.
        Returns:
            dict with warmup results and timings.
        """
        start = time.time()
        if self._initialized and not force:
            msg = "Controller already warmed up"
            LOGGER.info(msg)
            return {"status": "already_warmed", "timestamp": self._last_warmup_ts, "elapsed_s": 0.0}

        try:
            self.init_orchestrator()
            # optional: do a lightweight test run to ensure LLM & retrievers load
            test_q = self.cfg.get("warmup_query", "hello")
            # run a minimal orchestrator pipeline with global disabled to avoid external calls
            try:
                LOGGER.info("Running lightweight warmup query to prime components.")
                resp = self.orchestrator.run_query(test_q, max_iters=1, use_global=False, top_k_local=1)
                LOGGER.debug("Warmup run result keys: %s", list(resp.keys()))
            except Exception as e:
                LOGGER.warning("Warmup query failed (non-fatal): %s", e)

            self._last_warmup_ts = time.time()
            elapsed = self._last_warmup_ts - start
            LOGGER.info("Warmup completed in %.3fs", elapsed)
            return {"status": "ok", "elapsed_s": round(elapsed, 3)}
        except Exception as e:
            LOGGER.exception("Warmup failed: %s", e)
            raise ControllerError("Warmup failed") from e

    # -------------------------
    # Health checks
    # -------------------------
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a lightweight health check of core components.
        Returns a dict summarizing readiness.
        """
        status = {"ok": True, "components": {}, "timestamp": time.time()}

        # orchestrator readiness
        try:
            if self.orchestrator is None:
                status["components"]["orchestrator"] = {"ready": False, "reason": "not_initialized"}
                status["ok"] = False
            else:
                # check a few attributes safely
                attr_ok = all(hasattr(self.orchestrator, a) for a in ("local_retriever", "local_llm", "weighter"))
                status["components"]["orchestrator"] = {"ready": bool(attr_ok)}
                if not attr_ok:
                    status["ok"] = False
        except Exception as e:
            LOGGER.exception("Health check orchestrator error: %s", e)
            status["components"]["orchestrator"] = {"ready": False, "error": str(e)}
            status["ok"] = False

        # optional: check embedding index loaded
        try:
            lr = getattr(self.orchestrator, "local_retriever", None) if self.orchestrator else None
            if lr:
                stats = lr.get_index_stats()
                status["components"]["local_retriever"] = {"ready": True, "index_stats": stats}
            else:
                status["components"]["local_retriever"] = {"ready": False}
        except Exception as e:
            LOGGER.exception("Health check local_retriever error: %s", e)
            status["components"]["local_retriever"] = {"ready": False, "error": str(e)}
            status["ok"] = False

        # check local llm backend (best-effort)
        try:
            llm = getattr(self.orchestrator, "local_llm", None) if self.orchestrator else None
            if llm:
                status["components"]["local_llm"] = {"ready": True, "backend": llm.backend_name()}
            else:
                status["components"]["local_llm"] = {"ready": False}
        except Exception as e:
            LOGGER.exception("Health check local_llm error: %s", e)
            status["components"]["local_llm"] = {"ready": False, "error": str(e)}
            status["ok"] = False

        return status

    # -------------------------
    # Query processing
    # -------------------------
    def process_query(self, query: str, timeout_s: Optional[int] = None, **opts) -> Dict[str, Any]:
        """
        Process a single user query through the Orchestrator.

        Args:
            query: user text query
            timeout_s: optional timeout in seconds for this call (best-effort)
            opts: extra options passed to orchestrator.run_query (e.g., use_global, top_k_local)

        Returns:
            structured result from orchestrator.run_query

        Raises:
            ControllerError on serious failure
        """
        if not isinstance(query, str) or not query.strip():
            raise ControllerError("Empty query provided")

        # ensure orchestrator initialized
        if not self._initialized or self.orchestrator is None:
            LOGGER.info("Orchestrator not initialized; running warmup/init first.")
            self.warmup()

        timeout_s = int(timeout_s or self.default_timeout_s)
        start = time.time()
        try:
            # Run orchestrator (synchronous). Could be wrapped with a timeout thread if desired.
            LOGGER.info("Processing query (timeout=%ss): %s", timeout_s, query[:120])
            res = self.orchestrator.run_query(query, **opts)
            elapsed = time.time() - start
            res_meta = res.get("meta", {})
            res_meta["controller_elapsed_s"] = round(elapsed, 3)
            res["meta"] = res_meta
            LOGGER.info("Query processed in %.3fs (iterations=%s)", elapsed, res_meta.get("iters"))
            return res
        except Exception as e:
            tb = traceback.format_exc()
            LOGGER.exception("process_query failed: %s", e)
            raise ControllerError(f"process_query failed: {e}\n{tb}") from e

    # -------------------------
    # Batch processing helper
    # -------------------------
    def run_batch(self, queries: List[str], verbose: bool = False, **opts) -> List[Dict[str, Any]]:
        """
        Process a small list of queries sequentially.

        Args:
            queries: list of query strings (length limited by max_batch_size)
            verbose: include per-query debug info in result

        Returns:
            list of results (each is orchestrator-run result)
        """
        if not isinstance(queries, list):
            raise ControllerError("queries must be a list of strings")
        if len(queries) > self.max_batch_size:
            raise ControllerError(f"Batch too large (max {self.max_batch_size})")

        results = []
        for q in queries:
            try:
                r = self.process_query(q, **opts)
                if verbose:
                    r["_query"] = q
                results.append(r)
            except Exception as e:
                LOGGER.error("Batch processing: query failed: %s", e)
                results.append({"query": q, "error": str(e)})
        return results

    # -------------------------
    # Graceful shutdown (placeholder)
    # -------------------------
    def shutdown(self, wait: bool = True) -> None:
        """
        Optional graceful shutdown. Currently placeholder for releasing resources.
        """
        LOGGER.info("Controller shutdown requested (wait=%s).", wait)
        # If orchestrator/local LLM has explicit shutdown/free methods, call them here.
        try:
            if self.orchestrator:
                # attempt to free heavy objects if they expose methods
                llm = getattr(self.orchestrator, "local_llm", None)
                if llm and hasattr(llm, "shutdown"):
                    try:
                        llm.shutdown()
                        LOGGER.info("Local LLM shutdown completed.")
                    except Exception:
                        LOGGER.debug("Local LLM shutdown hook failed (non-fatal).")
        except Exception:
            LOGGER.debug("Shutdown encountered an error during release (non-fatal).")

    # -------------------------
    # Convenience factory
    # -------------------------
    @classmethod
    def from_config(cls, cfg: Optional[Dict[str, Any]] = None) -> "Controller":
        """Helper constructor that reads global settings and returns Controller."""
        # we could merge config from rq_config if needed
        merged = dict(cfg or {})
        return cls(merged)


# Simple CLI test
if __name__ == "__main__":
    c = Controller.from_config({})
    print("Warming up...")
    print(c.warmup())
    print("Health:", c.health_check())
    ans = c.process_query("How should I structure my research papers folder for machine learning?", use_global=True, max_iters=1)
    print("Answer:", ans.get("final_answer", "")[:100])
