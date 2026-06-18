from __future__ import annotations

import json
import math
import os
from pathlib import Path

from ..models import Chunk, RetrievedChunk


class MemoryVectorStore:
    """In-memory store.

    If ``path`` is given, the store is persisted to that JSON file: it is loaded
    on construction and rewritten after every mutation, so the index survives
    across separate processes (e.g. ``ingest`` then ``ask``). Without a path it
    is purely in-process (the default used by tests).
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self._rows: dict[str, tuple[Chunk, list[float]]] = {}
        self._path = Path(path).expanduser() if path else None
        if self._path and self._path.exists():
            self._load()

    async def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        for chunk, vec in zip(chunks, vectors, strict=True):
            self._rows[chunk.id] = (chunk, vec)
        self._save()

    async def search(self, vector: list[float], top_k: int = 8) -> list[RetrievedChunk]:
        scored = [
            RetrievedChunk(chunk=chunk, score=_cosine(vector, vec), retriever="dense")
            for chunk, vec in self._rows.values()
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    async def delete_by_file(self, file_name: str) -> None:
        self._rows = {
            cid: row for cid, row in self._rows.items() if row[0].metadata.file_name != file_name
        }
        self._save()

    async def all_chunks(self) -> list[Chunk]:
        return [chunk for chunk, _ in self._rows.values()]

    # --- persistence -------------------------------------------------------
    def _load(self) -> None:
        assert self._path is not None
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for row in data.get("rows", []):
            chunk = Chunk.model_validate(row["chunk"])
            self._rows[chunk.id] = (chunk, row["vector"])

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "rows": [
                {"chunk": chunk.model_dump(mode="json"), "vector": vec}
                for chunk, vec in self._rows.values()
            ]
        }
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self._path)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)
