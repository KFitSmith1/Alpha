"""Postgres + pgvector store (InsForge backend).

Schema lives in db/migrations/001_init.sql. Requires the `pgvector` extra:
    pip install "alpha-centurion[pgvector]"
"""
from __future__ import annotations

import json

from ..config import get_settings
from ..models import Chunk, ChunkMetadata, RetrievedChunk


class PgVectorStore:
    def __init__(self, dsn: str | None = None):
        import psycopg
        from pgvector.psycopg import register_vector

        self._conn = psycopg.connect(dsn or get_settings().database_url, autocommit=True)
        register_vector(self._conn)

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        rows = [
            (chunk.id, chunk.text, chunk.metadata.model_dump_json(), vec)
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        with self._conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (id, text, metadata, embedding)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE
                  SET text = EXCLUDED.text,
                      metadata = EXCLUDED.metadata,
                      embedding = EXCLUDED.embedding
                """,
                rows,
            )

    async def search(self, vector: list[float], top_k: int = 8) -> list[RetrievedChunk]:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, text, metadata, 1 - (embedding <=> %s::vector) AS score
                FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s
                """,
                (vector, vector, top_k),
            )
            rows = cur.fetchall()
        return [
            RetrievedChunk(
                chunk=Chunk(id=r[0], text=r[1], metadata=ChunkMetadata(**_load(r[2]))),
                score=float(r[3]),
                retriever="dense",
            )
            for r in rows
        ]

    async def delete_by_file(self, file_name: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE metadata->>'file_name' = %s", (file_name,))

    async def all_chunks(self) -> list[Chunk]:
        with self._conn.cursor() as cur:
            cur.execute("SELECT id, text, metadata FROM chunks")
            rows = cur.fetchall()
        return [Chunk(id=r[0], text=r[1], metadata=ChunkMetadata(**_load(r[2]))) for r in rows]


def _load(meta) -> dict:
    return meta if isinstance(meta, dict) else json.loads(meta)
