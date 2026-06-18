"""Citation agent.

Maps each [n] marker in the draft answer back to its retrieved chunk and
builds the reference list. A marker pointing at a chunk with no page number
is kept but annotated "page unknown"; a marker with no matching chunk is
flagged unsupported.
"""
from __future__ import annotations

import re

from ..models import Citation, RetrievedChunk

MARKER_RE = re.compile(r"\[(\d+)\]")


class CitationAgent:
    def map_citations(
        self, draft: str, results: list[RetrievedChunk]
    ) -> tuple[list[Citation], list[int]]:
        """Returns (citations actually used, unmatched marker numbers)."""
        used = sorted({int(m) for m in MARKER_RE.findall(draft)})
        citations: list[Citation] = []
        unmatched: list[int] = []
        for n in used:
            if 1 <= n <= len(results):
                chunk = results[n - 1].chunk
                note = ""
                m = chunk.metadata
                if m.source_type.value == "pdf" and m.page_number is None:
                    note = "page unknown"
                citations.append(
                    Citation(
                        index=n,
                        chunk_id=chunk.id,
                        label=chunk.citation_label(),
                        supported=True,
                        note=note,
                    )
                )
            else:
                unmatched.append(n)
        return citations, unmatched

    def uncited_sentences(self, draft: str) -> list[str]:
        """Factual-looking sentences with no [n] marker — candidates for the
        verification agent to flag."""
        sentences = re.split(r"(?<=[.!?])\s+", draft)
        flagged = []
        for s in sentences:
            s = s.strip()
            if not s or MARKER_RE.search(s):
                continue
            # Skip meta-statements about missing sources; those are allowed uncited.
            if re.search(r"\b(cannot be answered|no source|not in the (provided )?context|unknown)\b", s, re.I):
                continue
            if len(s) > 40:  # short connectives ("In short:") get a pass
                flagged.append(s)
        return flagged
