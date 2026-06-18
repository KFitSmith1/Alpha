"""Optional web search for queries needing facts after 2024.

Disabled unless SEARCH_API_KEY is set (Brave Search API). Results are wrapped
as web-source chunks so they flow through the same citation machinery as
local documents. External connectors (Gmail/Calendar/Contacts) are
deliberately NOT implemented here — per policy they're added only when
explicitly enabled, and any external *action* requires user confirmation.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import httpx

from ..config import get_settings
from ..models import Chunk, ChunkMetadata, RetrievedChunk, SourceType

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"


def search_enabled() -> bool:
    return bool(get_settings().search_api_key)


async def web_search(query: str, top_k: int = 4) -> list[RetrievedChunk]:
    if not search_enabled():
        return []
    s = get_settings()
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(
            BRAVE_URL,
            params={"q": query, "count": top_k},
            headers={"X-Subscription-Token": s.search_api_key},
        )
        resp.raise_for_status()
        data = resp.json()

    results: list[RetrievedChunk] = []
    now = datetime.now(timezone.utc)
    for i, item in enumerate(data.get("web", {}).get("results", [])[:top_k]):
        url = item.get("url", "")
        meta = ChunkMetadata(
            source_type=SourceType.web,
            file_name=url,
            title=item.get("title", url),
            url=url,
            created_at=now,
        )
        chunk = Chunk(
            id=hashlib.sha1(f"web::{url}".encode()).hexdigest()[:16],
            text=item.get("description", ""),
            metadata=meta,
        )
        results.append(RetrievedChunk(chunk=chunk, score=1.0 - i * 0.05, retriever="web"))
    return results
