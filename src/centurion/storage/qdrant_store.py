"""Qdrant store — the migration target once the corpus outgrows pgvector.

Requires the `qdrant` extra: pip install "alpha-centurion[qdrant]"
"""
from __future__ import annotations

import uuid

from ..config import get_settings
from ..models import Chunk, ChunkMetadata, RetrievedChunk


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantStore:
    def __init__(self, url: str | None = None, collection: str | None = None):
        from qdrant_client import QdrantClient

        s = get_settings()
        self._client = QdrantClient(url=url or s.qdrant_url)
        self._collection = collection or s.qdrant_collection
        self._dim = s.embedding_dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        from qdrant_client.models import Distance, VectorParams

        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                self._collection,
                vectors_config=VectorParams(size=self._dim, distance=Distance.COSINE),
            )

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=_point_id(chunk.id),
                vector=vec,
                payload={
                    "chunk_id": chunk.id,
                    "text": chunk.text,
                    "metadata": chunk.metadata.model_dump(mode="json"),
                },
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(self._collection, points)

    async def search(self, vector: list[float], top_k: int = 8) -> list[RetrievedChunk]:
        hits = self._client.query_points(self._collection, query=vector, limit=top_k).points
        return [
            RetrievedChunk(
                chunk=Chunk(
                    id=h.payload["chunk_id"],
                    text=h.payload["text"],
                    metadata=ChunkMetadata(**h.payload["metadata"]),
                ),
                score=float(h.score),
                retriever="dense",
            )
            for h in hits
        ]

    async def delete_by_file(self, file_name: str) -> None:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        self._client.delete(
            self._collection,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="metadata.file_name", match=MatchValue(value=file_name)
                    )
                ]
            ),
        )

    async def all_chunks(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection, limit=256, offset=offset, with_payload=True
            )
            chunks.extend(
                Chunk(
                    id=p.payload["chunk_id"],
                    text=p.payload["text"],
                    metadata=ChunkMetadata(**p.payload["metadata"]),
                )
                for p in points
            )
            if offset is None:
                return chunks
