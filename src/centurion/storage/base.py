from __future__ import annotations

from typing import Protocol

from ..models import Chunk, RetrievedChunk


class VectorStore(Protocol):
    """Storage backends: start on pgvector (InsForge Postgres), migrate to
    Qdrant when the corpus outgrows it. Same interface either way."""

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    async def search(self, vector: list[float], top_k: int = 8) -> list[RetrievedChunk]: ...

    async def delete_by_file(self, file_name: str) -> None:
        """Remove all chunks from a file (re-ingestion of updated documents)."""
        ...

    async def all_chunks(self) -> list[Chunk]:
        """Full corpus dump — used to build the BM25 keyword index."""
        ...
