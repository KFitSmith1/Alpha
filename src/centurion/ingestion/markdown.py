"""Obsidian vault ingestion.

Parses Markdown notes into heading-scoped chunks, capturing the metadata a
citation needs: note title, folder, heading, block ID, tags, frontmatter
properties, created/modified dates. Notes tagged as drafts/outdated (or in
excluded folders) are skipped.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import frontmatter

from ..config import get_settings
from ..models import Chunk, ChunkMetadata, SourceType

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
BLOCK_ID_RE = re.compile(r"\s\^([A-Za-z0-9-]+)\s*$")
INLINE_TAG_RE = re.compile(r"(?:^|\s)#([A-Za-z0-9_/-]+)")


def _chunk_id(file_name: str, heading: str, index: int) -> str:
    raw = f"{file_name}::{heading}::{index}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _note_tags(post: frontmatter.Post, body: str) -> list[str]:
    tags: list[str] = []
    fm_tags = post.get("tags") or []
    if isinstance(fm_tags, str):
        fm_tags = [t.strip() for t in fm_tags.split(",")]
    tags.extend(str(t).lstrip("#") for t in fm_tags)
    tags.extend(INLINE_TAG_RE.findall(body))
    return sorted({t.lower() for t in tags if t})


def _split_sections(body: str) -> list[tuple[str, str]]:
    """Split a note body into (heading, text) sections; text before the first
    heading gets an empty heading."""
    sections: list[tuple[str, str]] = []
    last_pos, last_heading = 0, ""
    for m in HEADING_RE.finditer(body):
        text = body[last_pos : m.start()].strip()
        if text:
            sections.append((last_heading, text))
        last_heading = m.group(2).strip()
        last_pos = m.end()
    tail = body[last_pos:].strip()
    if tail:
        sections.append((last_heading, tail))
    return sections


def parse_markdown_note(path: Path, vault_root: Path | None = None) -> list[Chunk]:
    """Parse one note into chunks. Returns [] if the note is excluded."""
    settings = get_settings()
    post = frontmatter.loads(path.read_text(encoding="utf-8"))
    body = post.content
    tags = _note_tags(post, body)

    if settings.exclude_tags & set(tags):
        return []
    status = str(post.get("status", "")).lower()
    if status in settings.exclude_tags:
        return []

    folder = ""
    if vault_root is not None:
        try:
            folder = str(path.parent.relative_to(vault_root))
        except ValueError:
            folder = str(path.parent)
        if folder == ".":
            folder = ""
        if {p.lower() for p in Path(folder).parts} & settings.exclude_folders:
            return []

    stat = path.stat()
    created = datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc)
    modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    if post.get("created"):
        try:
            created = datetime.fromisoformat(str(post["created"]))
        except ValueError:
            pass

    title = str(post.get("title") or path.stem)
    chunks: list[Chunk] = []
    for i, (heading, text) in enumerate(_split_sections(body)):
        block_match = BLOCK_ID_RE.search(text)
        meta = ChunkMetadata(
            source_type=SourceType.obsidian,
            file_name=path.name,
            title=title,
            section_heading=heading,
            paragraph_index=i,
            block_id=block_match.group(1) if block_match else "",
            folder=folder,
            tags=tags,
            properties={k: v for k, v in post.metadata.items() if k != "tags"},
            created_at=created,
            modified_at=modified,
        )
        chunks.append(Chunk(id=_chunk_id(path.name, heading, i), text=text, metadata=meta))
    return chunks


def parse_vault(vault_root: Path) -> Iterator[Chunk]:
    """Walk an Obsidian vault and yield chunks for every indexable note."""
    for path in sorted(vault_root.rglob("*.md")):
        if any(part.startswith(".") for part in path.relative_to(vault_root).parts):
            continue  # .obsidian, .trash, etc.
        yield from parse_markdown_note(path, vault_root)
