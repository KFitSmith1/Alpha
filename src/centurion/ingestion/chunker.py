"""Semantic-boundary chunking helpers.

We chunk on natural boundaries (headings handled upstream, then paragraphs),
merging small paragraphs and splitting oversized ones on sentence boundaries
so each chunk stays within a target size for embedding.
"""
from __future__ import annotations

import re

TARGET_CHARS = 1200
MIN_CHARS = 200

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def split_paragraphs(text: str) -> list[str]:
    """Split on blank lines, then normalize to target-sized chunks."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    merged: list[str] = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) < MIN_CHARS:
            buf = f"{buf}\n\n{p}".strip()
            continue
        if buf:
            merged.append(buf)
        buf = p
    if buf:
        merged.append(buf)

    out: list[str] = []
    for p in merged:
        out.extend(_split_oversized(p))
    return out


def _split_oversized(text: str) -> list[str]:
    if len(text) <= TARGET_CHARS:
        return [text]
    sentences = SENTENCE_RE.split(text)
    parts: list[str] = []
    buf = ""
    for s in sentences:
        if buf and len(buf) + len(s) > TARGET_CHARS:
            parts.append(buf.strip())
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        parts.append(buf.strip())
    return parts
