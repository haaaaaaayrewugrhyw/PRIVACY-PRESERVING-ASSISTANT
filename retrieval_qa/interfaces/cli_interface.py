"""
CLI Interface for the Retrieval-QA System
----------------------------------------

Provides a simple interactive command-line interface that talks to the
`Controller` → `Orchestrator` pipeline.

Usage:
    python -m retrieval_qa.interfaces.cli_interface
or
    python retrieval_qa/interfaces/cli_interface.py

Features:
 - Interactive loop with history
 - Colored terminal output (if colorama installed)
 - Batch-mode support: pass a query as command argument
 - Graceful exit handling
"""

from __future__ import annotations
import sys
import argparse
import traceback
import time
from typing import Optional, List

# internal imports
from retrieval_qa.controller import Controller
from retrieval_qa.utils.logger import get_logger

# Optional color output
try:
    from colorama import Fore, Style, init as color_init
    COLOR_AVAILABLE = True
    color_init()
except Exception:
    COLOR_AVAILABLE = False

LOGGER = get_logger("retrieval_qa.interfaces.cli_interface")


def _color(text: str, color: str) -> str:
    if not COLOR_AVAILABLE:
        return text
    return f"{getattr(Fore, color, '')}{text}{Style.RESET_ALL}"


def format_answer(resp: dict) -> str:
    """Format orchestrator response nicely for CLI."""
    if not resp:
        return "❌ No response."
    ans = resp.get("final_answer", "")
    conf = resp.get("drafts", [{}])[-1].get("confidence", None)
    intent = resp.get("intent", "")
    meta = resp.get("meta", {})
    elapsed = meta.get("timings", {}).get("total_s", None)

    out = []
    out.append("=" * 80)
    out.append(_color(f"🧠  Intent: {intent}", "CYAN"))
    if conf is not None:
        out.append(_color(f"🤔  Confidence: {conf:.2f}", "GREEN" if conf > 0.7 else "YELLOW"))
    if elapsed:
        out.append(_color(f"⏱️  Time: {elapsed:.2f}s", "MAGENTA"))
    out.append("-" * 80)
    out.append(_color(ans.strip(), "WHITE"))
    out.append("-" * 80)

    # show provenance summary
    prov = resp.get("provenance", {})
    if prov:
        local_docs = prov.get("local", [])
        global_docs = prov.get("global", [])
        out.append(_color("📂  Local Sources:", "CYAN"))
        for d in local_docs[:3]:
            out.append(f"   • {d.get('title','(untitled)')}")
        if global_docs:
            out.append(_color("🌐  Global Sources:", "CYAN"))
            for d in global_docs[:3]:
                title = d.get("title", "")
                url = d.get("url", "")
                out.append(f"   • {title} ({url})")
    out.append("=" * 80)
    return "\n".join(out)


def run_interactive(ctrl: Controller) -> None:
    """Interactive REPL mode."""
    print(_color("\n🔍 Retrieval-QA CLI — type a question or 'exit' to quit\n", "CYAN"))
    while True:
        try:
            query = input(_color("❓  Query> ", "YELLOW")).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Exiting.")
            break
        if query.lower() in {"exit", "quit"}:
            print("👋 Bye!")
            break
        if not query:
            continue

        try:
            resp = ctrl.process_query(query, use_global=True)
            print(format_answer(resp))
        except Exception as e:
            LOGGER.error("Query failed: %s", e)
            print(_color(f"⚠️  Error: {e}", "RED"))
            if LOGGER.level <= 10:
                traceback.print_exc()


def run_batch(ctrl: Controller, queries: List[str]) -> None:
    """Batch mode: process multiple queries passed via args."""
    print(_color(f"Running {len(queries)} queries in batch mode...\n", "CYAN"))
    results = ctrl.run_batch(queries)
    for r in results:
        print(format_answer(r))
        print("\n")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Retrieval-QA CLI Interface")
    parser.add_argument(
        "query",
        nargs="*",
        help="Single query string or multiple queries for batch mode. If omitted, launches interactive mode.",
    )
    parser.add_argument("--no-global", action="store_true", help="Disable global retrieval (local only).")
    parser.add_argument("--iters", type=int, default=1, help="Number of reasoning iterations (default: 1).")
    parser.add_argument("--warmup", action="store_true", help="Run warmup before first query.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug output.")
    args = parser.parse_args(argv)

    # Controller init
    ctrl = Controller.from_config({})
    if args.warmup:
        print(_color("⚙️  Warming up system...", "MAGENTA"))
        w = ctrl.warmup()
        print(_color(f"✅ Warmup complete in {w['elapsed_s']:.2f}s", "GREEN"))

    # Batch or interactive
    if args.query:
        run_batch(ctrl, args.query)
    else:
        run_interactive(ctrl)


if __name__ == "__main__":
    main()
