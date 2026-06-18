"""Page-aware PDF ingestion.

Extracts text per page, splits into paragraphs, and records file name,
page number, inferred section heading and paragraph index so every chunk
can be cited as e.g. 'Loan Handbook, PDF, p. 7, "Eligibility"'.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

from ..models import Chunk, ChunkMetadata, SourceType
from .chunker import split_paragraphs

# A short line in Title Case or ALL CAPS, no terminal punctuation -> likely a heading.
HEADING_LINE_RE = re.compile(r"^(?:[A-Z][\w'&-]*[ \t]*){1,8}$")


def _looks_like_heading(line: str) -> bool:
    line = line.strip()
    return 0 < len(line) <= 70 and not line.endswith((".", ",", ";", ":")) and bool(
        HEADING_LINE_RE.match(line)
    )


def parse_pdf(path: Path) -> list[Chunk]:
    from pypdf import PdfReader  # lazy import

    reader = PdfReader(str(path))
    stat = path.stat()
    modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    title = path.stem
    if reader.metadata and reader.metadata.title:
        title = reader.metadata.title

    chunks: list[Chunk] = []
    current_heading = ""
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for para_idx, para in enumerate(split_paragraphs(text)):
            first_line = para.splitlines()[0] if para.splitlines() else ""
            if _looks_like_heading(first_line):
                current_heading = first_line.strip()
            raw = f"{path.name}::{page_no}::{para_idx}"
            meta = ChunkMetadata(
                source_type=SourceType.pdf,
                file_name=path.name,
                title=title,
                page_number=page_no,
                section_heading=current_heading,
                paragraph_index=para_idx,
                modified_at=modified,
            )
            chunks.append(
                Chunk(id=hashlib.sha1(raw.encode()).hexdigest()[:16], text=para, metadata=meta)
            )
    return chunks
