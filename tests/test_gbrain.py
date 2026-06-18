"""Tests for GBrain MCP integration and RRF merge."""
from unittest.mock import AsyncMock, patch

import pytest

from centurion.config import get_settings
from centurion.integrations.gbrain import (
    _hits_to_chunks,
    gbrain_retrieve,
    merge_retrieved,
)
from centurion.models import Chunk, ChunkMetadata, RetrievedChunk, SourceType


def test_hits_to_chunks_normalises_gbrain_payload():
    hits = [
        {
            "slug": "pedro-franceschi",
            "title": "Pedro Franceschi",
            "content": "Co-founder of Brex.",
            "score": 0.92,
            "evidence": "vector+keyword",
        }
    ]
    results = _hits_to_chunks(hits)
    assert len(results) == 1
    assert results[0].chunk.metadata.source_type == SourceType.gbrain
    assert results[0].chunk.metadata.properties["gbrain_slug"] == "pedro-franceschi"
    assert "Brex" in results[0].chunk.text


def test_merge_retrieved_rrf_fuses_sources():
    a = Chunk(
        id="a",
        text="local",
        metadata=ChunkMetadata(source_type=SourceType.obsidian, file_name="note.md"),
    )
    b = Chunk(
        id="b",
        text="gbrain",
        metadata=ChunkMetadata(source_type=SourceType.gbrain, file_name="person"),
    )
    local = [RetrievedChunk(chunk=a, score=0.9, retriever="fused")]
    remote = [RetrievedChunk(chunk=b, score=0.8, retriever="gbrain")]
    merged = merge_retrieved(local, remote, top_k=2)
    assert len(merged) == 2
    ids = {m.chunk.id for m in merged}
    assert ids == {"a", "b"}


@pytest.mark.asyncio
async def test_gbrain_retrieve_calls_mcp(monkeypatch):
    monkeypatch.setenv("GBRAIN_MCP_URL", "http://localhost:3131/mcp")
    monkeypatch.setenv("GBRAIN_TOKEN", "gbrain_test")
    get_settings.cache_clear()

    payload = {
        "results": [
            {"slug": "project-x", "title": "Project X", "content": "Important project notes."}
        ]
    }

    with patch(
        "centurion.integrations.gbrain._mcp_call",
        new=AsyncMock(return_value=payload),
    ) as mock_call:
        results = await gbrain_retrieve("project notes", top_k=3)

    mock_call.assert_awaited_once()
    assert len(results) == 1
    assert results[0].chunk.metadata.source_type == SourceType.gbrain
