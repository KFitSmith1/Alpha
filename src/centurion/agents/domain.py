"""Domain expert agents.

One class, specialised by query type via a persona prompt and a model
preference (e.g. Kimi leads for coding, DeepSeek for reasoning-heavy
finance). Every expert is bound by the same contract: answer ONLY from the
provided context and tag every factual sentence with [n] chunk markers.
"""
from __future__ import annotations

from ..llm.registry import models_for
from ..llm.router import LLMClient
from ..models import QueryType, RetrievedChunk
from ..retrieval.hybrid import assemble_context

PERSONAS: dict[QueryType, str] = {
    QueryType.coding: "a senior software engineer",
    QueryType.research: "a meticulous research analyst",
    QueryType.business: "a pragmatic business advisor",
    QueryType.finance: "a careful financial analyst (not a licensed advisor)",
    QueryType.fitness: "an evidence-based fitness and health coach (not a doctor)",
    QueryType.religion: "a scholarly guide to religious traditions, scripture, and practice (not a clergy substitute)",
    QueryType.history: "a historian who grounds claims in primary and secondary sources",
    QueryType.metaphysics: "an expert in Qi Men Dun Jia, BaZi, and Western and Eastern occult, esoteric, and metaphysical systems",
    QueryType.marketing: "a strategic marketing and brand communications advisor",
    QueryType.law: "a careful legal research assistant (not a lawyer; no legal advice)",
    QueryType.medicine: "a guide to natural, holistic, energetic, and traditional medicine (not a physician; no medical advice)",
    QueryType.general: "a precise personal research assistant",
}

ANSWER_RULES = """\
Rules — these are absolute:
1. Use ONLY the numbered context below. Do not use outside knowledge for factual claims.
2. After EVERY factual sentence, cite the supporting chunk(s) as [n] (e.g. [1] or [1][3]).
3. If the context does not contain the answer (or part of it), say exactly which part
   cannot be answered from the available sources. Never guess.
4. Use the America/Toronto timezone and explicit dates (e.g. "June 11, 2026").
5. Keep paragraphs short. Use bullet points or tables only for concise data.
6. Do not reveal sensitive personal information beyond what the question requires."""


class DomainExpertAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def answer(
        self,
        query: str,
        results: list[RetrievedChunk],
        query_type: QueryType = QueryType.general,
    ) -> tuple[str, str]:
        """Returns (draft_answer_with_[n]_markers, model_used)."""
        persona = PERSONAS.get(query_type, PERSONAS[QueryType.general])
        context = assemble_context(results) if results else "(no context retrieved)"
        system = f"You are {persona} answering from a private knowledge base.\n\n{ANSWER_RULES}"
        user = f"Context:\n\n{context}\n\nQuestion: {query}"
        return await self.llm.complete(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            models=models_for(query_type),
            temperature=0.2,
            max_tokens=2048,
        )
