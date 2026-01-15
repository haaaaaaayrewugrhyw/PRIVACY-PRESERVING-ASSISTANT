"""
API Interface for Retrieval-QA System
-------------------------------------

This FastAPI server exposes REST endpoints for the Controller/Orchestrator pipeline.

Endpoints:
 - GET  /health        → quick readiness probe
 - POST /query         → run a single query through orchestrator
 - POST /batch         → run multiple queries sequentially
 - POST /refine        → (optional) refine an existing answer using feedback

Usage:
    uvicorn retrieval_qa.interfaces.api_interface:app --host 0.0.0.0 --port 8080 --reload
"""

from __future__ import annotations

import time
import traceback
import logging
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from retrieval_qa.controller import Controller
from retrieval_qa.utils.logger import get_logger

LOGGER = get_logger("retrieval_qa.interfaces.api_interface")

# Initialize FastAPI app
app = FastAPI(
    title="Retrieval-QA API",
    description="REST API for Local + Global Retrieval QA Pipeline (RAG System)",
    version="1.0.0",
)

# Global controller instance (lazy init)
controller: Optional[Controller] = None


# ------------------------------------------------------
# Pydantic Models
# ------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., description="User query text")
    use_global: bool = Field(True, description="Whether to include web/global retrieval")
    max_iters: int = Field(1, description="Number of reasoning iterations (default 1)")
    top_k_local: int = Field(5, description="Top-K local retrieval results")
    top_k_global: int = Field(3, description="Top-K global retrieval results")
    timeout_s: Optional[int] = Field(60, description="Optional timeout in seconds")

class BatchRequest(BaseModel):
    queries: List[str] = Field(..., description="List of user queries")
    use_global: bool = Field(True, description="Whether to include web/global retrieval")
    max_iters: int = Field(1, description="Number of reasoning iterations")
    top_k_local: int = Field(5, description="Top-K local retrieval results")
    top_k_global: int = Field(3, description="Top-K global retrieval results")

class RefineRequest(BaseModel):
    prompt: str = Field(..., description="Original context/query prompt")
    previous_answer: str = Field(..., description="Previous model output to refine")
    refine_instructions: Optional[str] = Field(None, description="Optional feedback or correction instructions")
    max_new_tokens: Optional[int] = Field(256, description="Limit on new tokens generated")

# ------------------------------------------------------
# Startup Events
# ------------------------------------------------------

@app.on_event("startup")
def startup_event():
    """Initialize controller on server start."""
    global controller
    try:
        controller = Controller.from_config({})
        LOGGER.info("Running warmup...")
        controller.warmup()
        LOGGER.info("Controller ready.")
    except Exception as e:
        LOGGER.exception("Startup failed: %s", e)
        raise RuntimeError("Controller initialization failed") from e


@app.on_event("shutdown")
def shutdown_event():
    """Graceful shutdown hook."""
    if controller:
        try:
            controller.shutdown()
        except Exception:
            LOGGER.warning("Graceful shutdown encountered issues.")
    LOGGER.info("API shutdown complete.")


# ------------------------------------------------------
# Routes
# ------------------------------------------------------

@app.get("/health")
def health_check():
    """Quick system health probe."""
    try:
        status = controller.health_check() if controller else {"ok": False, "reason": "controller_not_ready"}
        return JSONResponse(status)
    except Exception as e:
        LOGGER.exception("Health check failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Health check failed: {e}")


@app.post("/query")
def process_query(req: QueryRequest):
    """Process a single query."""
    start = time.time()
    if not controller:
        raise HTTPException(status_code=503, detail="Controller not initialized.")
    try:
        LOGGER.info(f"Processing API query: {req.query[:120]}")
        res = controller.process_query(
            query=req.query,
            use_global=req.use_global,
            max_iters=req.max_iters,
            top_k_local=req.top_k_local,
            top_k_global=req.top_k_global,
            timeout_s=req.timeout_s,
        )
        res["meta"]["api_elapsed_s"] = round(time.time() - start, 3)
        return JSONResponse(content=res)
    except Exception as e:
        LOGGER.exception("API query failed: %s", e)
        tb = traceback.format_exc(limit=3)
        raise HTTPException(status_code=500, detail={"error": str(e), "trace": tb})


@app.post("/batch")
def process_batch(req: BatchRequest):
    """Run multiple queries sequentially."""
    if not controller:
        raise HTTPException(status_code=503, detail="Controller not initialized.")
    try:
        LOGGER.info(f"Processing batch of {len(req.queries)} queries...")
        results = controller.run_batch(
            queries=req.queries,
            use_global=req.use_global,
            top_k_local=req.top_k_local,
            top_k_global=req.top_k_global,
        )
        return JSONResponse(content={"batch_size": len(req.queries), "results": results})
    except Exception as e:
        LOGGER.exception("Batch API failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Batch processing failed: {e}")


@app.post("/refine")
def refine_answer(req: RefineRequest):
    """
    Optional endpoint: refine an existing model answer using the LLM refinement logic.
    This does not run retrieval again — it reuses LLM reasoning to improve a previous answer.
    """
    if not controller:
        raise HTTPException(status_code=503, detail="Controller not initialized.")
    try:
        llm = getattr(controller.orchestrator, "local_llm", None)
        if not llm:
            raise RuntimeError("No LLM available in orchestrator.")

        LOGGER.info("Running refinement on previous answer...")
        refined = llm.generate_refine(
            prompt=req.prompt,
            previous_answer=req.previous_answer,
            refine_instructions=req.refine_instructions,
            max_new_tokens=req.max_new_tokens,
        )
        return JSONResponse(content=refined)
    except Exception as e:
        LOGGER.exception("Refine API failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Refine failed: {e}")


# ------------------------------------------------------
# Root route (info)
# ------------------------------------------------------

@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Retrieval-QA API running",
        "endpoints": {
            "/health": "system readiness probe",
            "/query": "POST a single query",
            "/batch": "POST multiple queries",
            "/refine": "POST refine request",
        },
        "version": "1.0.0",
    }


# ------------------------------------------------------
# Run locally (for quick test)
# ------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Retrieval-QA API server on http://127.0.0.1:8080")
    uvicorn.run("retrieval_qa.interfaces.api_interface:app", host="0.0.0.0", port=8080, reload=True)
