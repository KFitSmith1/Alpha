"""Final synthesiser.

Takes the (verified) draft and the mapped citations and produces the final
answer text with an appended reference list in the required format:

    References
    [1] Loan Handbook, PDF, p. 7, "Eligibility"
    [2] Obsidian note "Loan Requirements", heading "Eligibility"

If verification demanded revisions, the draft is rewritten once with the
issues attached before formatting.
"""
from __future__ import annotations

from ..llm.registry import models_for
from ..llm.router import LLMClient
from ..models import Citation, QueryType, Verdict, VerificationResult

REVISE_PROMPT = """\
You are revising a draft answer that failed fact-checking. Fix ONLY the listed
issues: remove or soften unsupported claims (or state that no source covers them),
resolve contradictions in favour of the cited sources, and keep all valid [n]
citation markers intact. Do not introduce new factual claims. Return only the
revised answer text."""


class Synthesizer:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def synthesize(
        self,
        query: str,
        draft: str,
        citations: list[Citation],
        verification: VerificationResult | None,
        query_type: QueryType = QueryType.general,
    ) -> str:
        text = draft
        if verification and verification.verdict in (Verdict.revise, Verdict.fail):
            issues = "\n".join(
                f"- unsupported: {c}" for c in verification.unsupported_claims
            ) + "\n" + "\n".join(f"- contradiction: {c}" for c in verification.contradictions)
            user = f"Question: {query}\n\nDraft:\n{draft}\n\nIssues:\n{issues}"
            text, _ = await self.llm.complete(
                [{"role": "system", "content": REVISE_PROMPT}, {"role": "user", "content": user}],
                models=models_for(query_type),
                temperature=0.1,
                max_tokens=2048,
            )
        return self.format_with_references(text, citations)

    @staticmethod
    def format_with_references(text: str, citations: list[Citation]) -> str:
        if not citations:
            return text
        lines = [text.rstrip(), "", "References"]
        for c in citations:
            suffix = f" ({c.note})" if c.note else ""
            lines.append(f"[{c.index}] {c.label}{suffix}")
        return "\n".join(lines)
