#!/usr/bin/env python3
"""
run.py — Top-level runner for the project.

Supported modes:
  - serve     : Start REST API (FastAPI/uvicorn) defined in retrieval_qa.interfaces.api_interface
  - cli       : Interactive CLI to run queries using Orchestrator
  - embed     : Run drive_embedder.main (sync embedder / sync with Drive)
  - test      : Run simple smoke tests for key modules
  - info      : Print configuration & paths

Example:
  python run.py serve --host 0.0.0.0 --port 8000
  python run.py cli
  python run.py embed --path /path/to/drive
"""

from __future__ import annotations

import os
import sys
import argparse
import signal
import logging
import traceback
from pathlib import Path
from typing import Optional, Dict, Any

# YAML config
import yaml

# Uvicorn for API serve
try:
    import uvicorn
except Exception:
    uvicorn = None

# Local project imports (these must exist)
# - orchestrator for CLI/query
# - api_interface exposes FastAPI app (app)
# - drive_embedder.main is expected to provide an entry function (main or run_embed)
from retrieval_qa.orchestrator import Orchestrator
from retrieval_qa.config.settings import config as rq_config
from retrieval_qa.utils.logger import get_logger

# api_interface is optional (only needed in serve mode)
try:
    from retrieval_qa.interfaces.api_interface import app as api_app  # FastAPI app
except Exception:
    api_app = None

# drive_embedder main (optional)
try:
    import ingestion.main as drive_main
except Exception:
    drive_main = None

# --- Logging setup ---------------------------------------------------------
DEFAULT_LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
LOGGER = get_logger("project.run")  # uses retrieval_qa.utils.logger

def setup_standard_logging(log_level: str = DEFAULT_LOG_LEVEL, log_file: Optional[str] = None):
    """
    Configure root logging. Uses retrieval_qa.utils.logger configured logger by default,
    but this ensures console handlers exist for when run.py is executed directly.
    """
    root = logging.getLogger()
    if root.handlers:
        # don't duplicate handlers if already configured
        return

    level = getattr(logging, log_level.upper(), logging.INFO)
    formatter = logging.Formatter("%(asctime)s — %(name)s — %(levelname)s — %(message)s")

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(formatter)
    root.addHandler(console)
    root.setLevel(level)

    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setLevel(level)
        fh.setFormatter(formatter)
        root.addHandler(fh)

# --- Config utilities -----------------------------------------------------
DEFAULT_CONFIG_PATHS = [
    Path("config/global_config.yaml"),
    Path("config/model_config.yaml"),
]

def load_yaml_config(paths: Optional[list] = None) -> Dict[str, Any]:
    """
    Load YAML config files and return merged dict.
    Later files override earlier ones.
    """
    out = {}
    paths = paths or DEFAULT_CONFIG_PATHS
    for p in paths:
        try:
            if Path(p).exists():
                with open(p, "r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh) or {}
                    out.update(data)
        except Exception as e:
            LOGGER.warning("Failed to load config %s: %s", p, e)
    return out

# --- Graceful shutdown helpers --------------------------------------------
_SHUTDOWN = False

def _signal_handler(signum, frame):
    global _SHUTDOWN
    LOGGER.info("Received signal %s — initiating shutdown.", signum)
    _SHUTDOWN = True

signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)

# --- CLI / REPL for queries ----------------------------------------------
def cli_loop(orchestrator: Orchestrator, initial_query: Optional[str] = None):
    """
    Simple interactive CLI loop. Type 'exit' to quit.
    """
    print("\n[Retrieval-QA CLI] Type your query and press Enter. Type 'exit' to quit.\n")
    q = initial_query
    while True:
        try:
            if not q:
                q = input("Query> ").strip()
            if not q:
                q = None
                continue
            if q.lower() in ("exit", "quit"):
                print("Bye.")
                break

            # Run query through orchestrator
            resp = orchestrator.run_query(q,trace=True)
            print("\n=== FINAL ANSWER ===\n")
            print(resp.get("final_answer") or "(no answer)")
            print("\n--- Provenance (top local/global) ---")
            prov = resp.get("provenance", {})
            print("Local results:", prov.get("local", [])[:3])
            print("Global results:", prov.get("global", [])[:3])
            print("\n--- metadata ---")
            print(resp.get("meta", {}))
            print("\n-------------------\n")
            q = None

            if _SHUTDOWN:
                LOGGER.info("Shutdown flag set, exiting CLI loop.")
                break
        except KeyboardInterrupt:
            print("\nInterrupted. Type 'exit' to quit.")
            q = None
        except Exception as e:
            LOGGER.exception("Error during CLI query: %s", e)
            q = None

# --- Serve mode -----------------------------------------------------------
def serve_api(host: str = "127.0.0.1", port: int = 8000, reload: bool = False, workers: int = 1):
    """
    Start uvicorn server for the FastAPI app.
    Expects retrieval_qa.interfaces.api_interface.app to be importable as `api_app`.
    """
    if api_app is None:
        LOGGER.error("API app not found (retrieval_qa.interfaces.api_interface.app). Cannot serve.")
        raise RuntimeError("API app not available.")

    if uvicorn is None:
        LOGGER.error("uvicorn is not installed. Please install uvicorn to run serve mode.")
        raise RuntimeError("uvicorn missing")

    LOGGER.info("Starting API server on %s:%d (reload=%s, workers=%d)", host, port, reload, workers)
    # run uvicorn programmatically
    uvicorn.run(api_app, host=host, port=port, log_level=DEFAULT_LOG_LEVEL.lower(), reload=reload, workers=workers)

# --- Embed mode -----------------------------------------------------------
def run_embedder(embedding_args: Optional[Dict[str, Any]] = None):
    """
    Execute the drive_embedder.main pipeline (if available).
    Expects drive_embedder.main to expose a function `main()` or `run_embed`.
    """
    if drive_main is None:
        LOGGER.error("drive_embedder.main not importable; embed mode unavailable.")
        raise RuntimeError("drive_embedder not available")

    # prefer main(), else run_embed()
    try:
        if hasattr(drive_main, "main"):
            LOGGER.info("Running drive_embedder.main.main()")
            return drive_main.main(**(embedding_args or {}))
        elif hasattr(drive_main, "run_embed"):
            LOGGER.info("Running drive_embedder.main.run_embed()")
            return drive_main.run_embed(**(embedding_args or {}))
        else:
            LOGGER.error("drive_embedder.main does not expose main() or run_embed().")
            raise RuntimeError("Invalid embedder entrypoint")
    except Exception:
        LOGGER.exception("drive embedding failed.")
        raise

# --- Smoke tests ---------------------------------------------------------
def smoke_test():
    """
    Basic sanity checks for core modules.
    """
    out = {"orchestrator": None, "local_retriever": None, "global_retriever": None}
    try:
        orch = Orchestrator({})
        out["orchestrator"] = "ok"
    except Exception as e:
        out["orchestrator"] = f"error: {e}"

    # note: more comprehensive tests belong in tests/ folder (pytest)
    return out

# --- Main -----------------------------------------------------------------
def main(argv: Optional[list] = None):
    import argparse
    import traceback
    import sys
    from pathlib import Path
    from datetime import datetime

    setup_standard_logging()

    parser = argparse.ArgumentParser(description="Project runner for Retrieval-QA system")
    parser.add_argument("mode", choices=["serve", "cli", "embed", "test", "info"], help="Mode to run")
    parser.add_argument("--host", default="127.0.0.1", help="Host for API serve")
    parser.add_argument("--port", type=int, default=8000, help="Port for API serve")
    parser.add_argument("--reload", action="store_true", help="Enable autoreload for server")
    parser.add_argument("--workers", type=int, default=1, help="Number of uvicorn workers")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file (overrides defaults)")
    parser.add_argument("--query", type=str, default=None, help="Initial query for CLI mode")
    parser.add_argument("--log-file", type=str, default=None, help="Optional path to a log file")
    args = parser.parse_args(argv)

    # Optional logging to file
    if args.log_file:
        setup_standard_logging(log_file=args.log_file)

    # Load configuration
    if args.config:
        cfg = load_yaml_config([args.config])
        LOGGER.info("Loaded config from %s", args.config)
    else:
        cfg = load_yaml_config()

    LOGGER.info("Starting runner in mode=%s", args.mode)

    # === Utility function to extract answers safely ===
    def extract_answer(data):
        """Recursively find text-like answers in nested dicts/lists."""
        if not data:
            return ""
        if isinstance(data, str):
            return data.strip()
        if isinstance(data, dict):
            for key in ("answer", "final_answer", "response", "output", "text", "content", "result"):
                if key in data:
                    val = data[key]
                    if isinstance(val, (dict, list)):
                        res = extract_answer(val)
                        if res:
                            return res
                    elif isinstance(val, str):
                        return val.strip()
            for v in data.values():
                res = extract_answer(v)
                if res:
                    return res
        if isinstance(data, (list, tuple)):
            for item in data:
                res = extract_answer(item)
                if res:
                    return res
        return ""

    try:
        if args.mode == "serve":
            serve_api(host=args.host, port=args.port, reload=args.reload, workers=args.workers)

        elif args.mode == "cli":
            # Optional rich printing
            try:
                from rich import print as rprint
                RICH_AVAILABLE = True
            except ImportError:
                rprint = print
                RICH_AVAILABLE = False

            from retrieval_qa.orchestrator import Orchestrator

            orch = Orchestrator(cfg.get("orchestrator", {}) if isinstance(cfg, dict) else {})

            rprint("[bold cyan]\n[Retrieval-QA CLI] Type your query and press Enter. Type 'exit' to quit.[/bold cyan]\n")

            while True:
                try:
                    user_query = args.query or input("Query> ").strip()
                    if user_query.lower() in {"exit", "quit"}:
                        rprint("\n👋 [bold green]Exiting Retrieval-QA CLI. Goodbye![/bold green]\n")
                        break
                    if not user_query:
                        continue

                    # === Run orchestrator ===
                    if hasattr(orch, "run_query"):
                        response = orch.run_query(user_query)
                    elif hasattr(orch, "handle_query"):
                        response = orch.handle_query(user_query)
                    elif hasattr(orch, "run"):
                        response = orch.run(user_query)
                    else:
                        raise AttributeError("Orchestrator has no compatible run method")

                    # === Extract safe fields ===
                    if isinstance(response, dict):
                        answer = extract_answer(response)
                        provenance = response.get("provenance", {})
                        metadata = response.get("metadata", {})
                    else:
                        answer, provenance, metadata = str(response), {}, {}

                    # === Display results ===
                    rprint("\n[bold bright_cyan]=== FINAL ANSWER ===[/bold bright_cyan]\n")

                    if answer:
                        rprint(f"[bold green]{answer.strip()}[/bold green]\n")
                    else:
                        rprint("[yellow]⚠️ No textual summary was produced.[/yellow]\n")

                    # === Provenance Section ===
                    if provenance:
                        print("\n--- Provenance ---")
                        globals_list = provenance.get("global", [])
                        locals_list = provenance.get("local", [])

                        if globals_list:
                            print("\n🌍 Global Sources:")
                            for doc in globals_list:
                                print(f"  • {doc.get('title','(no title)')} — {doc.get('url','')}")

                        if locals_list:
                            print("\n📘 Local Sources:")
                            for doc in locals_list:
                                print(f"  • {doc.get('title','(no title)')} — {doc.get('url','')}")

                    # === Metadata Section ===
                    if metadata:
                        import json
                        print("\n--- Metadata ---")
                        try:
                            print(json.dumps(metadata, indent=2))
                        except Exception:
                            print(str(metadata))

                    print("\n" + "-" * 70 + "\n")

                    # === Optional logging to file ===
                    log_path = Path("logs/system.log")
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(log_path, "a", encoding="utf-8") as logf:
                        logf.write(f"\n[{datetime.now()}] Query: {user_query}\n")
                        logf.write(f"Answer: {answer}\n")
                        logf.write(f"Metadata: {metadata}\n")
                        logf.write(f"Provenance: {provenance}\n")
                        logf.write("-" * 60 + "\n")

                    # one-time CLI query (used for debugging)
                    if args.query:
                        break

                except KeyboardInterrupt:
                    print("\n\n🛑 Interrupted. Exiting gracefully.")
                    break
                except Exception as e:
                    LOGGER.exception("Error in CLI loop: %s", e)
                    print(f"⚠️ Error: {e}")
                    continue

        elif args.mode == "embed":
            run_embedder({"config": cfg})

        elif args.mode == "test":
            res = smoke_test()
            print("Smoke test results:", res)

        elif args.mode == "info":
            print("=== Project Info ===")
            print("Project root:", Path(__file__).resolve().parents[0])
            print("Config (merged):")
            import pprint
            pprint.pprint(cfg)
            print("====================")
        else:
            parser.print_help()

    except Exception as e:
        LOGGER.exception("Fatal error in run.py: %s", e)
        traceback.print_exc()
        sys.exit(2)


if __name__ == "__main__":
    main()
