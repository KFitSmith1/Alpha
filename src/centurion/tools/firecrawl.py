"""Web crawling via the Firecrawl API.

Firecrawl turns URLs into clean markdown suitable for RAG ingestion. Use
``FIRECRAWL_API_KEY`` (from https://firecrawl.dev). Disabled when unset —
the pipeline falls back to Brave search snippets for live queries.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from ..config import get_settings
from ..ingestion.chunker import split_paragraphs
from ..models import Chunk, ChunkMetadata, SourceType

logger = logging.getLogger(__name__)

FIRECRAWL_BASE = "https://api.firecrawl.dev/v1"
CRAWL_POLL_INTERVAL = 2.0
CRAWL_MAX_WAIT = 120.0


def firecrawl_enabled() -> bool:
    return bool(get_settings().firecrawl_api_key)


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {get_settings().firecrawl_api_key}",
        "Content-Type": "application/json",
    }


def _page_to_chunks(page: dict[str, Any]) -> list[Chunk]:
    """Convert a Firecrawl page payload into heading-aware chunks."""
    meta = page.get("metadata") or {}
    url = meta.get("sourceURL") or meta.get("url") or page.get("url") or ""
    title = meta.get("title") or url
    markdown = page.get("markdown") or page.get("content") or ""
    if not markdown.strip():
        return []

    now = datetime.now(timezone.utc)
    chunks: list[Chunk] = []
    for i, text in enumerate(split_paragraphs(markdown)):
        chunk_id = hashlib.sha1(f"web::{url}::{i}".encode()).hexdigest()[:16]
        chunks.append(
            Chunk(
                id=chunk_id,
                text=text,
                metadata=ChunkMetadata(
                    source_type=SourceType.web,
                    file_name=url,
                    title=title,
                    url=url,
                    paragraph_index=i,
                    created_at=now,
                    properties={"crawler": "firecrawl"},
                ),
            )
        )
    return chunks


async def search_web(query: str, *, top_k: int = 4) -> list[dict[str, Any]]:
    """Search the web via Firecrawl and return raw result dicts."""
    if not firecrawl_enabled():
        raise RuntimeError("FIRECRAWL_API_KEY is not set")
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"{FIRECRAWL_BASE}/search",
            headers=_headers(),
            json={"query": query, "limit": top_k},
        )
        resp.raise_for_status()
        data = resp.json()
    if not data.get("success", True):
        raise RuntimeError(data.get("error") or "Firecrawl search failed")
    return data.get("data") or []


async def scrape_url(url: str) -> list[Chunk]:
    """Scrape a single URL and return chunks."""
    if not firecrawl_enabled():
        raise RuntimeError("FIRECRAWL_API_KEY is not set")
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"{FIRECRAWL_BASE}/scrape",
            headers=_headers(),
            json={"url": url, "formats": ["markdown"], "onlyMainContent": True},
        )
        resp.raise_for_status()
        data = resp.json()
    if not data.get("success", True):
        raise RuntimeError(data.get("error") or "Firecrawl scrape failed")
    page = data.get("data") or data
    return _page_to_chunks(page if isinstance(page, dict) else {"markdown": str(page), "url": url})


async def _poll_crawl(client: httpx.AsyncClient, status_url: str) -> list[dict[str, Any]]:
    deadline = asyncio.get_event_loop().time() + CRAWL_MAX_WAIT
    while asyncio.get_event_loop().time() < deadline:
        resp = await client.get(status_url, headers=_headers())
        resp.raise_for_status()
        data = resp.json()
        status = data.get("status")
        if status == "completed":
            return data.get("data") or []
        if status == "failed":
            raise RuntimeError(data.get("error") or "Firecrawl crawl failed")
        await asyncio.sleep(CRAWL_POLL_INTERVAL)
    raise TimeoutError(f"Crawl did not complete within {CRAWL_MAX_WAIT}s")


async def crawl_site(url: str, *, limit: int = 10) -> list[Chunk]:
    """Crawl a site (up to ``limit`` pages) and return chunks for all pages."""
    if not firecrawl_enabled():
        raise RuntimeError("FIRECRAWL_API_KEY is not set")
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"{FIRECRAWL_BASE}/crawl",
            headers=_headers(),
            json={
                "url": url,
                "limit": limit,
                "scrapeOptions": {"formats": ["markdown"], "onlyMainContent": True},
            },
        )
        resp.raise_for_status()
        job = resp.json()
        if not job.get("success", True):
            raise RuntimeError(job.get("error") or "Firecrawl crawl start failed")
        status_url = job.get("url")
        if not status_url:
            raise RuntimeError("Firecrawl did not return a crawl status URL")
        pages = await _poll_crawl(client, status_url)

    chunks: list[Chunk] = []
    for page in pages:
        chunks.extend(_page_to_chunks(page))
    return chunks
