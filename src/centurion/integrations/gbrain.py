"""GBrain hybrid retrieval via HTTP MCP.

GBrain (https://github.com/garrytan/gbrain) exposes ``search`` (keyword) and
``query`` (hybrid vector + BM25 + RRF) tools over MCP. Point
``GBRAIN_MCP_URL`` at your ``gbrain serve --http`` endpoint (e.g.
``http://localhost:3131/mcp``) and set ``GBRAIN_TOKEN`` from
``gbrain auth create``.

Results are merged with local Centurion retrieval using reciprocal rank fusion.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from ..config import get_settings
from ..models import Chunk, ChunkMetadata, RetrievedChunk, SourceType

logger = logging.getLogger(__name__)

RRF_K = 60


def gbrain_enabled() -> bool:
    s = get_settings()
    return bool(s.gbrain_mcp_url and s.gbrain_token)


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {get_settings().gbrain_token}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }


async def _mcp_call(tool: str, arguments: dict[str, Any]) -> Any:
    """Invoke an MCP tool over the GBrain HTTP transport."""
    s = get_settings()
    url = s.gbrain_mcp_url.rstrip("/")
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(url, headers=_headers(), json=payload)
        resp.raise_for_status()
        data = resp.json()
    if "error" in data:
        raise RuntimeError(data["error"].get("message") or str(data["error"]))
    result = data.get("result") or {}
    content = result.get("content") or []
    if not content:
        return result
    text = content[0].get("text", "")
    if not text:
        return result
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}


def _hits_to_chunks(hits: list[Any]) -> list[RetrievedChunk]:
    """Normalise GBrain search/query hits into Centurion RetrievedChunks."""
    now = datetime.now(timezone.utc)
    out: list[RetrievedChunk] = []
    for i, hit in enumerate(hits):
        if not isinstance(hit, dict):
            continue
        slug = hit.get("slug") or hit.get("page_slug") or hit.get("id") or f"hit-{i}"
        title = hit.get("title") or slug
        text = (
            hit.get("content")
            or hit.get("chunk")
            or hit.get("excerpt")
            or hit.get("text")
            or hit.get("snippet")
            or ""
        )
        if not text.strip():
            continue
        score = float(hit.get("score") or hit.get("rank") or (1.0 - i * 0.05))
        chunk_id = hashlib.sha1(f"gbrain::{slug}::{i}".encode()).hexdigest()[:16]
        chunk = Chunk(
            id=chunk_id,
            text=text.strip(),
            metadata=ChunkMetadata(
                source_type=SourceType.gbrain,
                file_name=slug,
                title=title,
                url=hit.get("url") or "",
                created_at=now,
                properties={
                    "gbrain_slug": slug,
                    "evidence": hit.get("evidence"),
                    "create_safety": hit.get("create_safety"),
                },
            ),
        )
        out.append(RetrievedChunk(chunk=chunk, score=score, retriever="gbrain"))
    return out


def _extract_hits(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    for key in ("results", "hits", "chunks", "pages", "data"):
        val = payload.get(key)
        if isinstance(val, list):
            return val
    return []


async def gbrain_retrieve(query: str, *, top_k: int = 6, hybrid: bool = True) -> list[RetrievedChunk]:
    """Query GBrain and return ranked chunks."""
    if not gbrain_enabled():
        return []
    tool = "query" if hybrid else "search"
    args: dict[str, Any] = {"query": query, "limit": top_k}
    try:
        payload = await _mcp_call(tool, args)
    except Exception as exc:  # noqa: BLE001 — degrade gracefully
        logger.warning("GBrain %s failed (%s); trying keyword search", tool, exc)
        if hybrid:
            try:
                payload = await _mcp_call("search", {"query": query, "limit": top_k})
            except Exception as exc2:  # noqa: BLE001
                logger.warning("GBrain search also failed (%s)", exc2)
                return []
        else:
            return []
    return _hits_to_chunks(_extract_hits(payload))[:top_k]


def merge_retrieved(
    *sources: list[RetrievedChunk],
    top_k: int = 6,
) -> list[RetrievedChunk]:
    """Fuse multiple retrieval lists with reciprocal rank fusion."""
    fused: dict[str, tuple[RetrievedChunk, float]] = {}
    for ranked in sources:
        for rank, item in enumerate(ranked):
            cid = item.chunk.id
            rrf = 1.0 / (RRF_K + rank + 1)
            if cid in fused:
                prev, score = fused[cid]
                # Keep the higher individual score chunk metadata
                keep = prev if prev.score >= item.score else item
                fused[cid] = (keep, score + rrf)
            else:
                fused[cid] = (item, rrf)
    out = [
        RetrievedChunk(chunk=item.chunk, score=score, retriever=item.retriever)
        for item, score in fused.values()
    ]
    out.sort(key=lambda r: r.score, reverse=True)
    return out[:top_k]
