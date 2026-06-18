"""Verification agent.

Checks the draft for unsupported claims, contradictions with the retrieved
context, and overstated evidence. Uses the reasoning model (DeepSeek R1
distill leads the chain) and emits a pass/revise/fail verdict. Structural
checks (uncited sentences, dangling markers) run deterministically first so
they are caught even if the LLM judgement fails.
"""
from __future__ import annotations

import logging

from ..llm.registry import models_for
from ..llm.router import LLMClient, parse_json_response
from ..models import QueryType, RetrievedChunk, Verdict, VerificationResult
from ..retrieval.hybrid import assemble_context
from .citation import CitationAgent

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a strict fact-checking agent. Compare the draft answer against the numbered
source context. Respond with ONLY a JSON object:
{
  "verdict": "pass" | "revise" | "fail",
  "unsupported_claims": [sentences asserting facts the context does not support],
  "contradictions": [statements that conflict with the context],
  "suggestions": [concrete revisions]
}
"fail" = the answer materially misrepresents the sources. "revise" = fixable issues.
Citing chunk [n] for a claim that chunk [n] does not actually support counts as unsupported."""


class VerificationAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self._citation = CitationAgent()

    async def verify(
        self, query: str, draft: str, results: list[RetrievedChunk]
    ) -> VerificationResult:
        # Deterministic structural checks first.
        uncited = self._citation.uncited_sentences(draft)
        _, unmatched = self._citation.map_citations(draft, results)
        structural = list(uncited)
        structural += [f"citation [{n}] does not match any retrieved source" for n in unmatched]

        llm_result = await self._llm_check(query, draft, results)
        unsupported = structural + [
            c for c in llm_result.unsupported_claims if c not in structural
        ]

        if llm_result.verdict == Verdict.fail:
            verdict = Verdict.fail
        elif unsupported or llm_result.contradictions:
            verdict = Verdict.revise
        else:
            verdict = Verdict.passed
        return VerificationResult(
            verdict=verdict,
            unsupported_claims=unsupported,
            contradictions=llm_result.contradictions,
            suggestions=llm_result.suggestions,
        )

    async def _llm_check(
        self, query: str, draft: str, results: list[RetrievedChunk]
    ) -> VerificationResult:
        context = assemble_context(results) if results else "(no context)"
        user = f"Question: {query}\n\nSource context:\n{context}\n\nDraft answer:\n{draft}"
        try:
            text, _ = await self.llm.complete(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                models=models_for(QueryType.finance),  # deepseek-led reasoning chain
                temperature=0.0,
                max_tokens=1024,
                json_mode=True,
            )
            data = parse_json_response(text)
            return VerificationResult(**data)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM verification failed (%s); structural checks only", exc)
            return VerificationResult(verdict=Verdict.passed)
