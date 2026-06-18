"""Hermes — the coordinator/manager agent.

Classifies the query, decides which specialists and models to run, and
returns a structured AgentPlan. Falls back to a keyword heuristic if the
model's JSON is unusable, so the pipeline never stalls on classification.
"""
from __future__ import annotations

import logging

from ..llm.registry import models_for
from ..llm.router import LLMClient, parse_json_response
from ..models import AgentPlan, QueryType

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are Hermes, the coordinator of a private retrieval-augmented assistant.
Classify the user's query and plan the agent flow. Respond with ONLY a JSON object:
{
  "query_type": one of ["coding","research","business","finance","fitness","religion","history","metaphysics","marketing","law","medicine","general"],
  "sources_required": boolean (true unless the query is pure chit-chat),
  "needs_web_search": boolean (true only if the answer requires facts after 2024 or external/current data),
  "needs_gbrain": boolean (true if the query may benefit from personal notes, contacts, projects, or knowledge graph memory stored in GBrain),
  "risk_level": "low" | "medium" | "high" (high = health, legal, financial, medical decisions),
  "recommended_models": ordered list from ["qwen","deepseek","kimi","claude","gpt"],
  "agent_plan": ordered list of agents to run, from ["retrieval","domain_expert","citation","verification","synthesis"],
  "reasoning": one short sentence
}
Use "metaphysics" for Qi Men Dun Jia, BaZi, tarot, astrology, Western/Eastern occult, and esoteric systems.
Use "medicine" for natural, holistic, energetic, traditional, herbal, and alternative healing topics.
Use "law" for statutes, contracts, compliance, and legal research (not casual advice).
Use "religion" for theology, scripture, ritual, and faith-tradition questions.
Use "history" for historical events, figures, periods, and historiography."""

_KEYWORD_HINTS: list[tuple[QueryType, tuple[str, ...]]] = [
    (QueryType.coding, ("code", "bug", "function", "python", "api", "error", "script")),
    (QueryType.finance, ("loan", "mortgage", "interest", "tax", "budget", "invest")),
    (QueryType.business, ("business", "client", "contract", "invoice", "revenue", "operations")),
    (QueryType.marketing, ("marketing", "brand", "campaign", "seo", "advertising", "copywriting", "funnel")),
    (QueryType.law, ("law", "legal", "statute", "regulation", "compliance", "lawsuit", "court", "contract law")),
    (QueryType.medicine, (
        "herbal", "holistic", "acupuncture", "ayurveda", "homeopathy", "tcm", "traditional medicine",
        "energetic healing", "naturopath", "supplement", "remedy", "chi energy", "meridian",
    )),
    (QueryType.religion, (
        "bible", "quran", "torah", "scripture", "theology", "buddhism", "christianity", "islam",
        "hinduism", "judaism", "ritual", "prayer", "religious",
    )),
    (QueryType.history, ("history", "historical", "century", "ancient", "medieval", "world war", "empire", "dynasty")),
    (QueryType.fitness, ("workout", "training", "diet", "protein", "exercise", "sleep", "gym")),
    (QueryType.metaphysics, (
        "qi men", "qimen", "bazi", "ba zi", "feng shui", "tarot", "astrology", "horoscope",
        "occult", "hermetic", "kabbalah", "i ching", "numerology", "divination", "esoteric",
        "magic", "grimoire", "alchemy", "chakra",
    )),
]


class HermesCoordinator:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def plan(self, query: str) -> AgentPlan:
        try:
            text, _ = await self.llm.complete(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                models=models_for(QueryType.general),
                temperature=0.0,
                max_tokens=400,
                json_mode=True,
            )
            data = parse_json_response(text)
            plan = AgentPlan(**data)
        except Exception as exc:  # noqa: BLE001 — degrade to heuristic
            logger.warning("Hermes classification failed (%s); using heuristic", exc)
            plan = self._heuristic(query)
        if not plan.agent_plan:
            plan.agent_plan = ["retrieval", "domain_expert", "citation", "verification", "synthesis"]
        if not plan.recommended_models:
            plan.recommended_models = ["qwen", "deepseek", "kimi", "claude", "gpt"]
        return plan

    def _heuristic(self, query: str) -> AgentPlan:
        q = query.lower()
        qtype = QueryType.general
        for candidate, words in _KEYWORD_HINTS:
            if any(w in q for w in words):
                qtype = candidate
                break
        return AgentPlan(
            query_type=qtype,
            sources_required=True,
            needs_web_search=False,
            risk_level=(
                "high"
                if qtype in (QueryType.finance, QueryType.law, QueryType.medicine)
                else "medium"
                if qtype in (QueryType.fitness, QueryType.religion, QueryType.metaphysics)
                else "low"
            ),
            reasoning="heuristic fallback classification",
        )
