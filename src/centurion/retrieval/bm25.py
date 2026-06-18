"""Small self-contained BM25 (Okapi) index for exact keyword search."""
from __future__ import annotations

import math
import re
from collections import Counter

from ..models import Chunk, RetrievedChunk

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self._chunks: list[Chunk] = []
        self._doc_freqs: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._avg_len = 0.0

    def build(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._doc_freqs = [Counter(tokenize(c.text)) for c in self._chunks]
        self._df = Counter()
        for freqs in self._doc_freqs:
            self._df.update(freqs.keys())
        lengths = [sum(f.values()) for f in self._doc_freqs]
        self._avg_len = (sum(lengths) / len(lengths)) if lengths else 0.0

    def search(self, query: str, top_k: int = 8) -> list[RetrievedChunk]:
        if not self._chunks:
            return []
        n = len(self._chunks)
        q_tokens = tokenize(query)
        results: list[RetrievedChunk] = []
        for chunk, freqs in zip(self._chunks, self._doc_freqs):
            doc_len = sum(freqs.values()) or 1
            score = 0.0
            for tok in q_tokens:
                tf = freqs.get(tok, 0)
                if not tf:
                    continue
                idf = math.log(1 + (n - self._df[tok] + 0.5) / (self._df[tok] + 0.5))
                score += idf * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * doc_len / (self._avg_len or 1))
                )
            if score > 0:
                results.append(RetrievedChunk(chunk=chunk, score=score, retriever="bm25"))
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
