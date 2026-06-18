"""Embedding providers.

- ApiEmbedder: any OpenAI-compatible embeddings endpoint (InsForge model
  gateway, DeepInfra, etc.) serving BAAI/bge-m3 or Qwen embedding models.
- LocalEmbedder: sentence-transformers (requires the `local-embeddings` extra).
- HashEmbedder: deterministic offline embeddings for tests/dev — NOT semantic.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from .config import get_settings


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class ApiEmbedder:
    def __init__(self, model: str | None = None, dim: int | None = None):
        from openai import AsyncOpenAI

        s = get_settings()
        self.model = model or s.embedding_model
        self.dim = dim or s.embedding_dim
        self._client = AsyncOpenAI(
            api_key=s.embedding_api_key or s.openrouter_api_key,
            base_url=s.embedding_api_base or s.openrouter_base_url,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        batch_size = 64
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = await self._client.embeddings.create(model=self.model, input=batch)
            out.extend(d.embedding for d in resp.data)
        return out


class LocalEmbedder:
    def __init__(self, model: str | None = None):
        from sentence_transformers import SentenceTransformer

        s = get_settings()
        self._model = SentenceTransformer(model or s.embedding_model)
        self.dim = self._model.get_sentence_embedding_dimension()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        import asyncio

        loop = asyncio.get_event_loop()
        vecs = await loop.run_in_executor(
            None,
            lambda: self._model.encode(
                texts, normalize_embeddings=True, batch_size=32, show_progress_bar=len(texts) > 50
            ),
        )
        return [v.tolist() for v in vecs]


class HashEmbedder:
    """Deterministic bag-of-words hashing into a fixed-size vector.

    Gives stable, offline 'embeddings' where texts sharing vocabulary land
    near each other — good enough to exercise the pipeline in tests.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def get_embedder() -> Embedder:
    provider = get_settings().embedding_provider
    if provider == "api":
        return ApiEmbedder()
    if provider == "local":
        return LocalEmbedder()
    return HashEmbedder()
