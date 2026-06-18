"""Hybrid retrieval: dense vector search + BM25 keyword search, fused with
Reciprocal Rank Fusion. An optional LLM reranking hook can reorder the fused
list before context assembly."""
from __future__ import annotations

from ..embeddings import Embedder
from ..models import RetrievedChunk
from ..storage.base import VectorStore
from .bm25 import BM25Index

RRF_K = 60  # standard RRF damping constant


class HybridRetriever:
    def __init__(self, store: VectorStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder
        self._bm25 = BM25Index()
        self._bm25_stale = True

    def mark_stale(self) -> None:
        """Call after ingestion so the keyword index rebuilds on next query."""
        self._bm25_stale = True

    async def _ensure_bm25(self) -> None:
        if self._bm25_stale:
            self._bm25.build(await self.store.all_chunks())
            self._bm25_stale = False

    async def retrieve(self, query: str, top_k: int = 6) -> list[RetrievedChunk]:
        await self._ensure_bm25()
        fetch_k = max(top_k * 3, 12)
        [qvec] = await self.embedder.embed([query])
        dense = await self.store.search(qvec, top_k=fetch_k)
        sparse = self._bm25.search(query, top_k=fetch_k)

        fused: dict[str, tuple[RetrievedChunk, float]] = {}
        for ranked in (dense, sparse):
            for rank, item in enumerate(ranked):
                cid = item.chunk.id
                rrf = 1.0 / (RRF_K + rank + 1)
                if cid in fused:
                    prev, score = fused[cid]
                    fused[cid] = (prev, score + rrf)
                else:
                    fused[cid] = (item, rrf)

        out = [
            RetrievedChunk(chunk=item.chunk, score=score, retriever="fused")
            for item, score in fused.values()
        ]
        out.sort(key=lambda r: r.score, reverse=True)
        return out[:top_k]


def assemble_context(results: list[RetrievedChunk]) -> str:
    """Build the numbered context block passed to the answering model.
    Chunk numbers here become the [n] citation indices in the answer."""
    blocks = []
    for i, r in enumerate(results, start=1):
        blocks.append(f"[{i}] {r.chunk.citation_label()}\n{r.chunk.text}")
    return "\n\n---\n\n".join(blocks)
