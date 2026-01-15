# retrieval_qa/retrieval/global_retriever.py
"""
Global Retriever (Pass 1/3)
---------------------------
Robust hybrid global retrieval module for building Context₂.

Pass 1 responsibilities:
 - Imports & dependencies
 - Config & logger wiring
 - Cache management (disk-based)
 - HTTP fetcher with polite scraping (robots.txt, rate limiting)
 - SearchLayer abstraction supporting:
     * Tavily (if available)
     * Google Custom Search (if API key provided)
     * DuckDuckGo fallback
 - Core exceptions and small utilities

Pass 2 will add:
 - Content extraction (trafilatura/newspaper fallback)
 - Summarization via LLMRefiner (local Mistral / OpenAI fallback)
 - Scoring & provenance assembly

Pass 3 will add:
 - Iterative pipeline, retries, unit-test helpers, and final retrieve() function
"""

from __future__ import annotations

import os
import io
import re
import time
import json
import math
import hashlib
import logging
import random
import socket
import shutil
import typing as t

from pathlib import Path
from urllib.parse import urlparse
from dataclasses import dataclass, field

# HTTP and parsing
import requests
from requests.adapters import HTTPAdapter, Retry
from bs4 import BeautifulSoup

# optional packages (use if installed)
try:
    import trafilatura
except Exception:
    trafilatura = None

try:
    from tavily import TavilyClient
except Exception:
    TavilyClient = None

try:
    from ddgs import DDGS

except Exception:
    DDGS = None

# OpenAI (optional)
try:
    import openai
except Exception:
    openai = None

# internal modules
from retrieval_qa.utils.logger import get_logger
from retrieval_qa.config.settings import config as rq_config

# ---------------------------------------------------------------------------
# Constants & cache paths
# ---------------------------------------------------------------------------
LOGGER = get_logger("retrieval_qa.retrieval.global_retriever")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "retrieval_qa" / "cache" / "global_retriever"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/116.0 Safari/537.36 retrieval-qa/1.0"
)

DEFAULT_HEADERS = {"User-Agent": USER_AGENT}
DEFAULT_TIMEOUT = 10  # seconds for HTTP requests

# polite scraping defaults
DEFAULT_MIN_DELAY = 0.8
DEFAULT_MAX_DELAY = 2.0
DEFAULT_REQUEST_RETRIES = 2

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class GlobalRetrieverError(Exception):
    """Base exception for global retriever errors."""

class SearchError(GlobalRetrieverError):
    """Search-specific failures."""

class FetchError(GlobalRetrieverError):
    """Page fetch/extract failures."""

# ---------------------------------------------------------------------------
# Utilities: caching
# ---------------------------------------------------------------------------
def _query_cache_path(query: str) -> Path:
    """Return path for a query cache file (json)."""
    digest = hashlib.sha256(query.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.json"

def load_query_cache(query: str) -> t.Optional[dict]:
    p = _query_cache_path(query)
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        LOGGER.exception("Failed to load cache for query.")
        return None

def save_query_cache(query: str, data: dict) -> None:
    p = _query_cache_path(query)
    try:
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        LOGGER.debug("Saved cache for query -> %s", p)
    except Exception:
        LOGGER.exception("Failed to write query cache.")

# small in-memory LRU (very simple)
from collections import OrderedDict
class SimpleLRUCache:
    def __init__(self, maxsize: int = 128):
        self.maxsize = maxsize
        self.cache = OrderedDict()

    def get(self, key):
        try:
            val = self.cache.pop(key)
            self.cache[key] = val
            return val
        except KeyError:
            return None

    def set(self, key, value):
        if key in self.cache:
            self.cache.pop(key)
        elif len(self.cache) >= self.maxsize:
            self.cache.popitem(last=False)
        self.cache[key] = value

MEM_CACHE = SimpleLRUCache(maxsize=256)

# ---------------------------------------------------------------------------
# Utilities: HTTP session with retries & polite scraping
# ---------------------------------------------------------------------------
def get_requests_session(timeout=DEFAULT_TIMEOUT, retries=3, backoff_factor=0.3) -> requests.Session:
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    retry = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET", "POST"])
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    # set default timeout via wrapper (we won't change session.timeout)
    session.request = functools_partial_request_with_timeout(session.request, timeout)
    return session

# helper: wrap requests.Session.request to include default timeout (clean)
def functools_partial_request_with_timeout(orig_request_func, timeout):
    def wrapped(method, url, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"] = timeout
        return orig_request_func(method, url, **kwargs)
    return wrapped

# robots.txt checking (basic)
_ROBOTS_CACHE = {}
def allowed_by_robots(url: str, user_agent: str = USER_AGENT) -> bool:
    try:
        parsed = urlparse(url)
        netloc = parsed.netloc
        if netloc in _ROBOTS_CACHE:
            rp = _ROBOTS_CACHE[netloc]
            return rp.can_fetch(user_agent, url)
        import urllib.robotparser as robotparser
        rp = robotparser.RobotFileParser()
        robots_url = f"{parsed.scheme}://{netloc}/robots.txt"
        rp.set_url(robots_url)
        try:
            rp.read()
        except Exception:
            # If robots cannot be fetched, default to allowing but with caution
            _ROBOTS_CACHE[netloc] = rp
            return True
        _ROBOTS_CACHE[netloc] = rp
        return rp.can_fetch(user_agent, url)
    except Exception:
        return True

# polite sleep
def polite_delay(min_delay=DEFAULT_MIN_DELAY, max_delay=DEFAULT_MAX_DELAY):
    t = random.uniform(min_delay, max_delay)
    LOGGER.debug("Sleeping for %.2fs before next request", t)
    time.sleep(t)

# simple domain normalization
def normalize_url(url: str) -> str:
    if not url:
        return url
    parsed = urlparse(url)
    if not parsed.scheme:
        return "http://" + url
    return url

# ---------------------------------------------------------------------------
# Search Layer: unified interface for multiple search backends
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str
    rank: int = 0
    extra: dict = field(default_factory=dict)

class SearchLayer:
    """
    Abstraction over search backends:
      - Tavily (if available & api key configured)
      - Google Custom Search (if api key & cx provided)
      - DuckDuckGo fallback (if installed)
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg or {}
        self.tavily_key = self.cfg.get("tavily_api_key") or os.getenv("TAVILY_API_KEY")
        self.google_key = self.cfg.get("google_api_key") or os.getenv("GOOGLE_API_KEY")
        self.google_cx = self.cfg.get("google_cx") or os.getenv("GOOGLE_CX")
        self.max_results = int(self.cfg.get("num_results", 5))
        self.client_tavily = TavilyClient(api_key=self.tavily_key) if (TavilyClient and self.tavily_key) else None

    def search(self, query: str) -> t.List[SearchResult]:
        """
        Try Tavily -> Google -> DuckDuckGo fallback.
        Return list of SearchResult objects.
        """
        cached = MEM_CACHE.get(("search", query))
        if cached:
            LOGGER.debug("SearchLayer: cache hit for query")
            return cached

        # Try Tavily first
        if self.client_tavily:
            try:
                LOGGER.info("SearchLayer: attempting Tavily for query")
                raw = self.client_tavily.search(query=query, search_depth="advanced", max_results=self.max_results)
                results = []
                for i, item in enumerate(raw.get("results", [])):
                    results.append(SearchResult(
                        title=item.get("title") or "",
                        url=item.get("url") or "",
                        snippet=(item.get("content") or "")[:800],
                        source="tavily",
                        rank=i+1,
                        extra=item
                    ))
                MEM_CACHE.set(("search", query), results)
                return results
            except Exception as e:
                LOGGER.warning("Tavily search failed: %s", e)

        # Try Google Custom Search
        if self.google_key and self.google_cx:
            try:
                LOGGER.info("SearchLayer: attempting Google Custom Search for query")
                params = {
                    "key": self.google_key,
                    "cx": self.google_cx,
                    "q": query,
                    "num": min(self.max_results, 10)
                }
                resp = requests.get("https://www.googleapis.com/customsearch/v1", params=params, headers=DEFAULT_HEADERS, timeout=15)
                resp.raise_for_status()
                payload = resp.json()
                items = payload.get("items", [])
                results = []
                for i, it in enumerate(items[: self.max_results]):
                    results.append(SearchResult(
                        title=it.get("title", ""),
                        url=it.get("link", ""),
                        snippet=it.get("snippet", "")[:800],
                        source="google",
                        rank=i+1,
                        extra=it
                    ))
                MEM_CACHE.set(("search", query), results)
                return results
            except Exception as e:
                LOGGER.warning("Google search failed: %s", e)

        # DuckDuckGo fallback
        if DDGS:
            try:
                LOGGER.info("SearchLayer: attempting DuckDuckGo search for query")
                with DDGS() as ddgs:
                    results = []
                    for i, r in enumerate(ddgs.text(query, max_results=self.max_results)):
                        results.append(SearchResult(
                            title=r.get("title") or "",
                            url=r.get("href") or "",
                            snippet=r.get("body") or "",
                            source="duckduckgo",
                            rank=i+1,
                            extra=r
                        ))
                MEM_CACHE.set(("search", query), results)
                return results
            except Exception as e:
                LOGGER.warning("DuckDuckGo search failed: %s", e)

        # No backends available
        LOGGER.error("No search backend available (Tavily/Google/DuckDuckGo missing).")
        raise SearchError("No search backend available.")
# -------------------------
# Pass 2A: Scraper / Extractor / Content Cache
# -------------------------

import hashlib
from datetime import datetime, timedelta
from urllib.parse import urljoin
from pathlib import Path

# reuse LOGGER, PROJECT_ROOT, CACHE_DIR, DEFAULT_HEADERS, polite_delay, allowed_by_robots, normalize_url, get_requests_session
CONTENT_CACHE_DIR = CACHE_DIR / "pages"
CONTENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# TTL for page cache (hours)
# TTL for page cache (hours) — safe access
try:
    PAGE_CACHE_TTL_HOURS = getattr(
        getattr(rq_config.global_, "retrieval", object()),
        "page_cache_ttl_hours",
        72
    )
except Exception:
    PAGE_CACHE_TTL_HOURS = 72



def _page_cache_path(url: str) -> Path:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return CONTENT_CACHE_DIR / f"{digest}.json"

def load_page_cache(url: str) -> t.Optional[dict]:
    p = _page_cache_path(url)
    if not p.exists():
        return None
    try:
        mtime = datetime.fromtimestamp(p.stat().st_mtime)
        if PAGE_CACHE_TTL_HOURS > 0 and datetime.utcnow() - mtime > timedelta(hours=PAGE_CACHE_TTL_HOURS):
            LOGGER.debug("Page cache expired for url: %s", url)
            try:
                p.unlink()
            except Exception:
                pass
            return None
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        LOGGER.exception("Failed to load page cache for url: %s", url)
        return None

def save_page_cache(url: str, data: dict) -> None:
    p = _page_cache_path(url)
    try:
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        LOGGER.debug("Saved page cache for url -> %s", p)
    except Exception:
        LOGGER.exception("Failed to write page cache for url: %s", url)

class PageFetcher:
    """
    Fetch page HTML content politely and return the raw HTML + final_url + status.
    Uses requests.Session with retries and obeys robots.txt.
    """

    def __init__(self, min_delay=DEFAULT_MIN_DELAY, max_delay=DEFAULT_MAX_DELAY, timeout=DEFAULT_TIMEOUT):
        self.session = get_requests_session(timeout=timeout, retries=DEFAULT_REQUEST_RETRIES)
        self.min_delay = float(min_delay)
        self.max_delay = float(max_delay)

    def fetch(self, url: str) -> t.Optional[dict]:
        url = normalize_url(url)
        # Check robots
        try:
            if not allowed_by_robots(url):
                LOGGER.warning("Robots.txt disallows scraping: %s", url)
                return None
        except Exception as e:
            LOGGER.debug("Robots check error, continuing: %s", e)

        # Load from cache if available
        cached = load_page_cache(url)
        if cached:
            LOGGER.debug("PageFetcher: loaded cached page for %s", url)
            return cached

        # Polite delay
        polite_delay(self.min_delay, self.max_delay)

        # Fetch
        try:
            LOGGER.info("Fetching URL: %s", url)
            resp = self.session.get(url, headers=DEFAULT_HEADERS, timeout=DEFAULT_TIMEOUT)
            resp.raise_for_status()
            final_url = resp.url
            content_type = resp.headers.get("Content-Type", "")
            html = resp.text
            out = {
                "url": final_url,
                "status_code": resp.status_code,
                "content_type": content_type,
                "html": html,
                "fetched_at": datetime.utcnow().isoformat(),
            }
            save_page_cache(url, out)
            return out
        except requests.RequestException as e:
            LOGGER.warning("Page fetch failed (%s): %s", url, e)
            return None

# Extraction utilities
def extract_with_trafilatura(html_bundle: dict) -> t.Optional[str]:
    """
    Use trafilatura (if available) to extract main readable text from HTML bundle.
    'html_bundle' is the dict returned by PageFetcher.fetch()
    """
    if trafilatura is None:
        return None
    html = html_bundle.get("html")
    if not html:
        return None
    try:
        txt = trafilatura.extract(html, include_comments=False, include_tables=False)
        if txt:
            # basic normalization: collapse whitespace
            txt = re.sub(r"\s+\n", "\n", txt).strip()
            return txt
    except Exception as e:
        LOGGER.debug("Trafilatura extraction failed: %s", e)
    return None

def extract_with_bs4(html_bundle: dict) -> t.Optional[str]:
    """
    A fallback extraction using BeautifulSoup: get text from main <article>, <main>, or body.
    This is noisier but works when trafilatura not available.
    """
    html = html_bundle.get("html")
    if not html:
        return None
    try:
        soup = BeautifulSoup(html, "html.parser")
        # try common main/article tags
        candidate = soup.find("main") or soup.find("article")
        if candidate:
            text = candidate.get_text(separator="\n", strip=True)
        else:
            body = soup.body
            text = body.get_text(separator="\n", strip=True) if body else soup.get_text(separator="\n", strip=True)
        text = re.sub(r"\n{2,}", "\n\n", text).strip()
        return text[:200000]  # cap to avoid insane sizes
    except Exception as e:
        LOGGER.debug("BeautifulSoup extraction failed: %s", e)
        return None
def _safe_extract_text(raw_text: str) -> str:
    """Clean up noisy or empty snippets into readable fallback text."""
    if not raw_text:
        return ""
    txt = re.sub(r"<[^>]+>", " ", raw_text)  # remove HTML tags
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:1000]  # cap at 1k chars

class ContentEnricher:
    """
    Given SearchResult objects (from SearchLayer), fetch and extract the page content,
    returning enriched dictionaries that include:
      - content: extracted text (or snippet fallback)
      - content_length
      - fetch_time_s
      - fetch_status_code
    """

    def __init__(self, fetcher: t.Optional[PageFetcher] = None):
        self.fetcher = fetcher or PageFetcher()
        # maximum characters to keep per page (configurable)
        self.max_chars = int(getattr(rq_config.global_.retrieval, "max_page_chars", 50000))


    def enrich(self, results: t.List[SearchResult], deep: bool = True) -> t.List[dict]:
        enriched = []
        for res in results:
            url = res.url
            entry = {
                "title": res.title,
                "url": url,
                "snippet": res.snippet,
                "source": res.source,
                "rank": res.rank,
                "extra": res.extra,
                "content": None,
                "content_length": 0,
                "fetch_time_s": None,
                "status_code": None,
            }
            if not deep:
                entry["content"] = res.snippet
                entry["content_length"] = len(res.snippet or "")
                enriched.append(entry)
                continue

            t0 = time.time()
            page = self.fetcher.fetch(url)
            t1 = time.time()
            if page:
                entry["fetch_time_s"] = round(t1 - t0, 3)
                entry["status_code"] = page.get("status_code")
                # try trafilatura first
                # 1) Try Trafilatura
                content = extract_with_trafilatura(page) if trafilatura else None

                # 2) Try BeautifulSoup fallback
                if not content:
                    content = extract_with_bs4(page)

                # 3) If still nothing, use snippet
                if not content:
                    content = res.snippet or ""

                # 4) Final cleanup (HTML removal + whitespace)
                content = _safe_extract_text(content)

                # 5) Truncate to avoid giant pages
                max_len = self.max_chars
                if len(content) > max_len:
                    content = content[:max_len]


                # Fallback sanitize
                content = _safe_extract_text(content)
                if not content:
                    content = f"Could not extract readable text from {url}."

                # truncate and normalize
                if len(content) > self.max_chars:
                    content = content[: self.max_chars]

                entry["content"] = content
                entry["content_length"] = len(content)
                entry["snippet"] = content[:400] + ("..." if len(content) > 400 else "")
                enriched.append(entry)

            else:
                # failed to fetch; use snippet
                entry["content"] = res.snippet or ""
                entry["content_length"] = len(entry["content"])
                enriched.append(entry)
        return enriched
# -------------------------
# Pass 2B: LLMRefiner (OpenAI + local transformers fallback)
# -------------------------

from math import ceil

class LLMRefiner:
    """
    Take enriched results (list of dict containing 'title','url','content','snippet') and
    produce a concise, factual summary string. Supports:
      - OpenAI chat completions (preferred if API key available)
      - Local transformers summarization (fallback) via 'facebook/bart-large-cnn' or similar
    """

    def __init__(self, cfg: dict = None):
        cfg = cfg or {}
        self.backend = cfg.get("llm_backend", rq_config.model.llm.model_name if hasattr(rq_config.model, "llm") else "openai")
        self.openai_key = cfg.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
        self.local_model_name = cfg.get("local_model_name", "sshleifer/distilbart-cnn-12-6")
        self.max_summary_tokens = int(cfg.get("max_summary_tokens", 512))
        self.max_input_chars = int(cfg.get("max_input_chars", 30000))  # cap aggregated input

        # Prepare OpenAI client if available & key present
        self.openai_available = openai is not None and bool(self.openai_key)
        if self.openai_available:
            openai.api_key = self.openai_key

        # Prepare local pipeline if transformers available
        try:
            from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
            self.transformers_pipeline = pipeline("summarization", model=self.local_model_name, device=0 if rq_config.model.llm.device.startswith("cuda") else -1)
            LOGGER.info("Local transformers summarization pipeline initialized (%s).", self.local_model_name)
            self.transformers_available = True
        except Exception as e:
            LOGGER.warning("Transformers summarizer not available or failed to init: %s", e)
            self.transformers_pipeline = None
            self.transformers_available = False

    def _build_prompt(self, query: str, docs: t.List[dict]) -> str:
        """
        Create a prompt for the LLM summarizer. We include:
          - user query
          - a numbered list of short snippets (title + snippet)
        We cap total characters to self.max_input_chars.
        """
        parts = [f"User query: {query}\n\nSummarize the key facts from the following search results. Be concise, factual, and include provenance (source URLs)."]
        total = 0
        for i, d in enumerate(docs):
            snippet = (d.get("content") or d.get("snippet") or "")[:600]
            block = f"[{i+1}] Title: {d.get('title','')}\nURL: {d.get('url')}\nText: {snippet}\n\n"
            if total + len(block) > self.max_input_chars:
                break
            parts.append(block)
            total += len(block)
        prompt = "\n".join(parts)
        return prompt

    def _openai_summarize(self, query: str, docs: t.List[dict]) -> str:
        """
        Use OpenAI ChatCompletion API (gpt-4o-mini or similar) to summarize.
        Include provenance and short bullets.
        """
        prompt = self._build_prompt(query, docs)
        try:
            # Use chat completion if available
            resp = openai.ChatCompletion.create(
                model="gpt-4o-mini" if "gpt-4o-mini" else "gpt-4o",
                messages=[
                    {"role": "system", "content": "You are a fact-focused summarizer. Produce a short summary (3-6 sentences) with provenance links."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=self.max_summary_tokens,
            )
            # response parsing robust
            choices = resp.get("choices") or []
            if choices:
                text = choices[0].get("message", {}).get("content") or choices[0].get("text") or ""
                return text.strip()
        except Exception as e:
            LOGGER.warning("OpenAI summarization failed: %s", e)
        # fallback: join top 3 snippets
        fallback = "\n".join([d.get("snippet","") for d in docs[:3]])
        return fallback

    def _local_summarize(self, query: str, docs: t.List[dict]) -> str:
        """Summarize using local transformers pipeline if available."""
        if not self.transformers_available or self.transformers_pipeline is None:
            return ""
        # Construct concatenated text blocks and chunk if needed
        blocks = []
        for d in docs:
            text = (d.get("content") or d.get("snippet") or "")[:2000]
            blocks.append(text)
        joined = "\n\n".join(blocks)
        # If longer than model limit, chunk
        max_chunk = 1024 * 5
        if len(joined) > max_chunk:
            chunks = [joined[i:i+max_chunk] for i in range(0, len(joined), max_chunk)]
            summaries = []
            for ch in chunks:
                out = self.transformers_pipeline(ch, max_length=200, min_length=60, do_sample=False)
                summaries.append(out[0]["summary_text"])
            final = "\n".join(summaries)
            return final
        else:
            out = self.transformers_pipeline(joined, max_length=200, min_length=60, do_sample=False)
            return out[0]["summary_text"]

    def summarize_documents(self, query: str, docs: t.List[dict]) -> str:
        """
        Top-level summarization wrapper. Tries OpenAI first (if available), falls back
        to local transformers, else returns concatenated snippets.
        """
        if not docs:
            return ""
        # prefer OpenAI if available
        if self.openai_available:
            try:
                return self._openai_summarize(query, docs)
            except Exception as e:
                LOGGER.warning("OpenAI summarizer failed, falling back: %s", e)

        if self.transformers_available:
            try:
                local_out = self._local_summarize(query, docs)
                if local_out:
                    return local_out
            except Exception as e:
                LOGGER.warning("Local summarizer failed: %s", e)

        # simple fallback
        return "\n".join([d.get("snippet","") for d in docs[:3]])
# retrieval_qa/retrieval/global_retriever.py
"""
GlobalRetriever (Pass 3/3 - Final)
----------------------------------
Complete orchestration of hybrid web + LLM global retrieval pipeline.

Flow:
  SearchLayer.search(query) -> List[SearchResult]
  ContentEnricher.enrich(results) -> List[enriched dicts]
  LLMRefiner.summarize_documents(query, enriched_docs) -> summary_text (global)
  (Optional) compute per-doc confidence using embeddings
  Return structured Context2 dict.

Outputs:
  {
    "query": ...,
    "summary": "...",          # merged global summary (if requested)
    "documents": [             # list of docs with provenance
       {
         "title": ...,
         "url": ...,
         "summary": ...,
         "score": 0.87,       # score/confidence (0..1)
         "fetch_time_s": ...,
         "content_length": ...,
       }, ...
    ],
    "timings": {...},
    "raw": { "search_results": [...], "enriched": [...] }
  }
"""



import time
import json
import math
from typing import List, Dict, Any, Optional

# Reuse definitions and utilities from Pass 1/2
# (Assumes Pass1/Pass2 content already present in the same file:
#  LOGGER, SearchLayer, SearchResult, PageFetcher, ContentEnricher,
#  LLMRefiner, load_query_cache, save_query_cache, load_page_cache, etc.)
#
# If you split file, import the classes/modules accordingly.

# For embedding-based scoring (optional)
try:
    from sentence_transformers import SentenceTransformer, util as st_util
except Exception:
    SentenceTransformer = None
    st_util = None

# Grab config
from retrieval_qa.config.settings import config as rq_config
from retrieval_qa.utils.logger import get_logger

LOGGER = get_logger("retrieval_qa.retrieval.global_retriever_final")

# -------------------------
# Helper: safe access config
# -------------------------
def _get_cfg_section(name: str, default=None):
    try:
        g = rq_config.global_
        return getattr(g, name, default) if hasattr(g, name) else default
    except Exception:
        return default

# -------------------------
# GlobalRetriever class
# -------------------------
class GlobalRetrieverFinal:
    """
    Final orchestrator that combines search, scraping, summarization and scoring.

    Key options (from global_config or passed to constructor):
      - num_results: number of search results to request
      - deep: whether to fetch + extract full page content
      - summarize: whether to produce a merged global summary
      - score_with_embeddings: whether to compute relevance scores using embeddings
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}
        # merge config defaults from retrieval_qa config
        global_section = getattr(rq_config, "global_", None)
        retr_cfg = {}
        if global_section:
            # safe attempt to get nested config dicts; pydantic models expose attributes
            try:
                # if you used the earlier YAML structure, adjust keys accordingly
                retr_cfg["num_results"] = getattr(global_section, "retrieval").top_k_global if getattr(global_section, "retrieval", None) else cfg.get("num_results", 5)
            except Exception:
                retr_cfg["num_results"] = cfg.get("num_results", 5)
        # override with passed cfg
        self.num_results = int(cfg.get("num_results", retr_cfg.get("num_results", 5)))
        self.deep = bool(cfg.get("deep", True))
        self.summarize = bool(cfg.get("summarize", True))
        self.score_with_embeddings = bool(cfg.get("score_with_embeddings", True))
        self.max_docs_for_summary = int(cfg.get("max_docs_for_summary", 3))
        self.min_score = float(cfg.get("min_score", 0.0))  # min score to include doc in final list
        # instantiate components
        self.search_layer = SearchLayer(cfg or {})
        self.content_enricher = ContentEnricher()
        self.llm_refiner = LLMRefiner(cfg or {})
        # optional embedder for scoring
        self.embedder = None
        if self.score_with_embeddings and SentenceTransformer is not None:
            try:
                emb_model = getattr(rq_config.model.llm, "embedding_model", None) or "sentence-transformers/all-MiniLM-L6-v2"
                LOGGER.info("Loading embedding model for scoring: %s", emb_model)
                self.embedder = SentenceTransformer(emb_model)
            except Exception as e:
                LOGGER.warning("Failed to load embedding model, disabling embedding scoring: %s", e)
                self.embedder = None
                self.score_with_embeddings = False
        else:
            if self.score_with_embeddings:
                LOGGER.info("SentenceTransformer not installed or not configured; skipping embedding scoring.")
                self.score_with_embeddings = False

    # -------------------------
    # Orchestration: retrieve
    # -------------------------
    def retrieve(
        self,
        query: str,
        num_results: Optional[int] = None,
        deep: Optional[bool] = None,
        summarize: Optional[bool] = None,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """
        Main entrypoint.

        Args:
          query: user query string
          num_results: override default number of search results
          deep: override deep-fetching setting
          summarize: override summary generation
          use_cache: attempt to use disk cache for entire pipeline

        Returns:
          structured dict (Context2) with documents, summary, timings, provenance
        """
        start_t = time.time()
        num_results = int(num_results or self.num_results)
        deep = self.deep if deep is None else bool(deep)
        summarize = self.summarize if summarize is None else bool(summarize)

        # Try to load high-level cache for this query
        if use_cache:
            cached = load_query_cache(query)
            if cached:
                cached_age = time.time() - cached.get("meta", {}).get("timestamp", start_t)
                LOGGER.info("GlobalRetriever: cache hit for query (age %.1fs)", cached_age)
                return cached

        # Stage 1: search
        search_start = time.time()
        try:
            raw_results = self.search_layer.search(query)[:num_results]
        except Exception as e:
            LOGGER.exception("Search failed: %s", e)
            raw_results = []
        search_end = time.time()

        # Stage 2: content enrichment (scrape + extract)
        enrich_start = time.time()
        enriched = []
        if raw_results:
            try:
                enriched = self.content_enricher.enrich(raw_results, deep=deep)
            except Exception as e:
                LOGGER.warning("Content enrichment failed: %s", e)
                # fallback - convert SearchResult to lightweight entries
                enriched = []
                for r in raw_results:
                    enriched.append({
                        "title": r.title,
                        "url": r.url,
                        "snippet": r.snippet,
                        "source": r.source,
                        "rank": r.rank,
                        "content": r.snippet,
                        "content_length": len(r.snippet or ""),
                        "fetch_time_s": None,
                        "status_code": None,
                    })
        enrich_end = time.time()

        # Stage 3: per-document summarization (optional shorter document-level summary)
        docs_for_summary = enriched[: self.max_docs_for_summary] if enriched else []
        # for each doc, create short summary snippet if content is long (LLMRefiner could be used per-doc)
        per_doc_summaries = []
        for doc in docs_for_summary:
            # If content is short, use it; else ask LLMRefiner for a short doc-level summary
            content = doc.get("content") or doc.get("snippet") or ""
            if not content:
                doc_summary = ""
            elif len(content) < 600:
                doc_summary = content.strip()
            else:
                try:
                    doc_summary = self.llm_refiner.summarize_documents(query, [doc])  # summarizing single doc
                except Exception as e:
                    LOGGER.debug("Per-doc summarization failed for %s: %s", doc.get("url"), e)
                    doc_summary = (content[:600] + "...") if len(content) > 600 else content
            per_doc_summaries.append(doc_summary)

        # Stage 4: merged global summary (use LLMRefiner on multiple enriched docs)
        global_summary = ""
        if summarize and enriched:
            try:
                top_docs = enriched[: self.max_docs_for_summary]
                global_summary = self.llm_refiner.summarize_documents(query, top_docs)
                if not global_summary.strip():
                    raise ValueError("Empty summary output.")
            except Exception as e:
                LOGGER.warning("Global summarization failed: %s", e)
                fallback_snips = [d.get("snippet") or d.get("content") or "" for d in enriched[:3]]
                global_summary = " ".join(fallback_snips) or "No summary could be generated."


        # Stage 5: scoring — compute relevance score per doc (0..1)
        doc_entries = []
        scores = []
        if self.score_with_embeddings and self.embedder:
            try:
                # compute embeddings for query and docs (use snippets+title)
                query_emb = self.embedder.encode(query, convert_to_numpy=True, normalize_embeddings=True)
                texts = [ (d.get("title") or "") + "\n" + (d.get("snippet") or "") for d in enriched ]
                doc_embs = self.embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
                # cosine similarities
                # using dot since embeddings normalized
                sims = (doc_embs @ query_emb.reshape(-1,1)).flatten()
                # normalize to 0..1
                min_s, max_s = float(sims.min()), float(sims.max())
                # avoid divide by zero
                denom = (max_s - min_s) if max_s > min_s else 1.0
                sims_norm = [ float((s - min_s) / denom) for s in sims ]
                scores = sims_norm
            except Exception as e:
                LOGGER.warning("Embedding scoring failed: %s", e)
                scores = []
        else:
            # fallback simple heuristic: shorter distance by rank
            scores = [ max(0.0, 1.0 - (i * 0.07)) for i in range(len(enriched)) ]

        # assemble doc entries
        for i, doc in enumerate(enriched):
            summary_text = (
    per_doc_summaries[i] 
    if i < len(per_doc_summaries) and per_doc_summaries[i] 
    else (doc.get("snippet") or "")
)

            snippet_text = (
                doc.get("snippet") 
                or summary_text[:300]
            )

            entry = {
                "title": doc.get("title") or "Untitled Document",
                "url": doc.get("url") or "",
                "summary": summary_text.strip(),
                "snippet": snippet_text.strip(),
                "score": float(scores[i]) if i < len(scores) else 0.0,
                "fetch_time_s": doc.get("fetch_time_s"),
                "content_length": doc.get("content_length") or len(snippet_text),
                "source": doc.get("source") or "global",
                "rank": doc.get("rank"),
            }

            if entry["score"] >= self.min_score:
                doc_entries.append(entry)

        # sort docs by score desc, then rank
        doc_entries = sorted(doc_entries, key=lambda x: (-x["score"], x.get("rank", 9999)))
        if not doc_entries:
            # Safety fallback to prevent pipeline crash
            doc_entries = [{
                "title": "No documents found",
                "url": "",
                "summary": global_summary or "",
                "snippet": global_summary[:300] if global_summary else "",
                "score": 0.0,
                "content_length": len(global_summary),
                "source": "global",
                "rank": 1
            }]

        # construct final result
        end_t = time.time()
        result = {
            "meta": {
                "query": query,
                "num_results_requested": num_results,
                "num_results_returned": len(doc_entries),
                "timestamp": time.time(),
                "timings": {
                    "total_s": round(end_t - start_t, 3),
                    "search_s": round(search_end - search_start, 3),
                    "enrich_s": round(enrich_end - enrich_start, 3),
                },
            },
            "summary": global_summary,
            "documents": doc_entries,
            "raw": {
                "search_results": [r.__dict__ for r in raw_results],
                "enriched": enriched,
            },
        }

        # cache high-level result
        try:
            save_query_cache(query, result)
        except Exception as e:
            LOGGER.debug("Failed to save query cache: %s", e)
        if not isinstance(result, dict) or "documents" not in result:
            LOGGER.error("GlobalRetrieverFinal produced invalid structure. Auto-repairing.")
            result = {
                "summary": global_summary,
                "documents": doc_entries,
                "meta": {
                    "query": query,
                    "timestamp": time.time(),
                    "error_repaired": True
                },
                "raw": {}
            }

        return result


# -------------------------
# CLI / quick test
# -------------------------
if __name__ == "__main__":
    import argparse, yaml, pprint

    parser = argparse.ArgumentParser()
    parser.add_argument("--query", "-q", required=True, help="Query to retrieve")
    parser.add_argument("--no-deep", action="store_true", help="Disable deep page fetching (scraping)")
    parser.add_argument("--no-summary", action="store_true", help="Disable merged summary generation")
    parser.add_argument("--num", "-n", type=int, default=5, help="Number of search results to fetch")
    args = parser.parse_args()

    # optionally load config file
    cfg = {}
    try:
        with open("config/global_config.yaml", "r") as fh:
            cfg_full = yaml.safe_load(fh)
            cfg = cfg_full.get("global_retriever", {}) if isinstance(cfg_full, dict) else {}
    except Exception:
        pass

    gr = GlobalRetrieverFinal(cfg)
    out = gr.retrieve(args.query, num_results=args.num, deep=(not args.no_deep), summarize=(not args.no_summary))
    pprint.pprint(out)
