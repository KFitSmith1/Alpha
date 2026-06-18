"""Core data models shared across ingestion, retrieval and agents."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    obsidian = "obsidian"
    pdf = "pdf"
    docx = "docx"
    spreadsheet = "spreadsheet"
    web = "web"
    gbrain = "gbrain"


class ChunkMetadata(BaseModel):
    """Everything needed to produce a citation for a chunk."""

    source_type: SourceType
    file_name: str
    title: str = ""
    page_number: int | None = None  # PDFs
    section_heading: str = ""
    paragraph_index: int | None = None
    block_id: str = ""  # Obsidian ^block-id
    folder: str = ""
    tags: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)  # frontmatter
    created_at: datetime | None = None
    modified_at: datetime | None = None
    url: str = ""  # web sources


class Chunk(BaseModel):
    id: str
    text: str
    metadata: ChunkMetadata

    def citation_label(self) -> str:
        """Human-readable reference, e.g.
        'Loan Handbook, PDF, p. 7, "Eligibility"' or
        'Obsidian note "Loan Requirements", heading "Eligibility"'.
        """
        m = self.metadata
        if m.source_type == SourceType.obsidian:
            parts = [f'Obsidian note "{m.title or m.file_name}"']
            if m.section_heading:
                parts.append(f'heading "{m.section_heading}"')
            if m.block_id:
                parts.append(f"block ^{m.block_id}")
        elif m.source_type == SourceType.web:
            parts = [m.title or m.url, m.url]
        elif m.source_type == SourceType.gbrain:
            slug = m.properties.get("gbrain_slug") or m.file_name
            parts = [f'GBrain page "{m.title or slug}"', f"slug {slug}"]
        else:
            parts = [m.title or m.file_name, m.source_type.value.upper()]
            parts.append(f"p. {m.page_number}" if m.page_number is not None else "page unknown")
            if m.section_heading:
                parts.append(f'"{m.section_heading}"')
            if m.paragraph_index is not None:
                parts.append(f"para. {m.paragraph_index}")
        if m.modified_at:
            parts.append(m.modified_at.strftime("%Y-%m-%d"))
        return ", ".join(p for p in parts if p)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    retriever: str = "dense"  # dense | bm25 | fused


class QueryType(str, Enum):
    coding = "coding"
    research = "research"
    business = "business"
    finance = "finance"
    fitness = "fitness"
    religion = "religion"
    history = "history"
    metaphysics = "metaphysics"  # Qi Men, BaZi, Western & Eastern occult/esoteric
    marketing = "marketing"
    law = "law"
    medicine = "medicine"  # natural, holistic, energetic, traditional
    general = "general"


class AgentPlan(BaseModel):
    """Returned by the Hermes coordinator."""

    query_type: QueryType = QueryType.general
    sources_required: bool = True
    needs_web_search: bool = False
    needs_gbrain: bool = False  # query personal GBrain knowledge graph
    risk_level: str = "low"  # low | medium | high
    recommended_models: list[str] = Field(default_factory=list)
    agent_plan: list[str] = Field(default_factory=list)
    reasoning: str = ""


class Citation(BaseModel):
    index: int  # [1], [2], ...
    chunk_id: str
    label: str
    supported: bool = True
    note: str = ""  # e.g. "page unknown"


class ClaimCheck(BaseModel):
    claim: str
    chunk_id: str | None = None
    supported: bool
    note: str = ""


class Verdict(str, Enum):
    passed = "pass"
    revise = "revise"
    fail = "fail"


class VerificationResult(BaseModel):
    verdict: Verdict
    unsupported_claims: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


class Answer(BaseModel):
    text: str
    citations: list[Citation] = Field(default_factory=list)
    plan: AgentPlan | None = None
    verification: VerificationResult | None = None
    model_used: str = ""
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
