import json

from conftest import FakeLLM

from centurion.agents import CitationAgent, HermesCoordinator, Synthesizer, VerificationAgent
from centurion.llm.registry import models_for
from centurion.models import (
    Chunk,
    ChunkMetadata,
    Citation,
    QueryType,
    RetrievedChunk,
    SourceType,
    Verdict,
)


def _chunk(cid: str, text: str, heading: str = "Eligibility") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            id=cid,
            text=text,
            metadata=ChunkMetadata(
                source_type=SourceType.obsidian,
                file_name="Loan Requirements.md",
                title="Loan Requirements",
                section_heading=heading,
            ),
        ),
        score=1.0,
    )


async def test_coordinator_parses_model_json():
    plan_json = json.dumps(
        {
            "query_type": "finance",
            "sources_required": True,
            "needs_web_search": False,
            "risk_level": "medium",
            "recommended_models": ["deepseek", "qwen"],
            "agent_plan": ["retrieval", "domain_expert", "citation", "verification", "synthesis"],
            "reasoning": "loan question",
        }
    )
    plan = await HermesCoordinator(FakeLLM([plan_json])).plan("What credit score for the loan?")
    assert plan.query_type == QueryType.finance
    assert plan.sources_required is True
    assert "verification" in plan.agent_plan


async def test_coordinator_falls_back_to_heuristic_on_bad_json():
    plan = await HermesCoordinator(FakeLLM(["not json at all"])).plan(
        "How should I structure my workout split?"
    )
    assert plan.query_type == QueryType.fitness
    assert plan.agent_plan  # default plan injected


async def test_coordinator_heuristic_routes_occult_and_medicine():
    occult = await HermesCoordinator(FakeLLM(["bad"])).plan("What does the Hermetic tarot signify?")
    assert occult.query_type == QueryType.metaphysics
    med = await HermesCoordinator(FakeLLM(["bad"])).plan("What herbs support liver detox in TCM?")
    assert med.query_type == QueryType.medicine
    law = await HermesCoordinator(FakeLLM(["bad"])).plan("What does this statute require for compliance?")
    assert law.query_type == QueryType.law


def test_citation_agent_maps_markers_and_flags_unmatched():
    results = [_chunk("c1", "You need a credit score of 680.")]
    draft = "You need a credit score of 680 [1]. Rates are about 5% [2]."
    citations, unmatched = CitationAgent().map_citations(draft, results)
    assert len(citations) == 1
    assert citations[0].index == 1
    assert "Loan Requirements" in citations[0].label
    assert unmatched == [2]


def test_citation_agent_flags_uncited_factual_sentences():
    draft = (
        "You need a credit score of 680 [1]. "
        "The maximum amortization period for an uninsured mortgage is thirty years."
    )
    flagged = CitationAgent().uncited_sentences(draft)
    assert len(flagged) == 1
    assert "amortization" in flagged[0]


async def test_verification_revise_when_claims_unsupported():
    results = [_chunk("c1", "You need a credit score of 680.")]
    draft = "You need a credit score of 680 [1]. Interest rates will definitely fall next year."
    llm = FakeLLM(
        [
            json.dumps(
                {
                    "verdict": "revise",
                    "unsupported_claims": ["Interest rates will definitely fall next year."],
                    "contradictions": [],
                    "suggestions": ["Remove the rate prediction."],
                }
            )
        ]
    )
    result = await VerificationAgent(llm).verify("loan question", draft, results)
    assert result.verdict == Verdict.revise
    assert any("rates" in c.lower() for c in result.unsupported_claims)


async def test_verification_passes_clean_answer():
    results = [_chunk("c1", "You need a credit score of 680.")]
    draft = "You need a credit score of 680 [1]."
    llm = FakeLLM(
        [json.dumps({"verdict": "pass", "unsupported_claims": [], "contradictions": [],
                     "suggestions": []})]
    )
    result = await VerificationAgent(llm).verify("loan question", draft, results)
    assert result.verdict == Verdict.passed


def test_synthesizer_appends_reference_list():
    citations = [
        Citation(index=1, chunk_id="c1",
                 label='Obsidian note "Loan Requirements", heading "Eligibility"'),
        Citation(index=2, chunk_id="c2", label="Loan Handbook, PDF, page unknown",
                 note="page unknown"),
    ]
    out = Synthesizer.format_with_references("Answer text [1][2].", citations)
    assert "References" in out
    assert '[1] Obsidian note "Loan Requirements", heading "Eligibility"' in out
    assert "[2] Loan Handbook, PDF, page unknown (page unknown)" in out


def test_model_priority_chain():
    ids = models_for(QueryType.general)
    assert ids[0].startswith("deepseek/")
    assert any("qwen" in m for m in ids)
    assert any("kimi" in m for m in ids)
    assert any("anthropic" in m for m in ids)
    assert any("openai" in m for m in ids)
    # Coding leads with Kimi per the routing policy.
    assert models_for(QueryType.coding)[0].startswith("moonshotai/")
