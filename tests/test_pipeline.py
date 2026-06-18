"""End-to-end pipeline test: ingest the sample vault, ask a question, and
assert the answer is cited, verified and assembled correctly — fully offline
(FakeLLM + hash embeddings + in-memory store)."""
import json

from conftest import FakeLLM

from centurion.ingestion import parse_vault
from centurion.models import QueryType, Verdict
from centurion.pipeline import Pipeline

PLAN = json.dumps(
    {
        "query_type": "finance",
        "sources_required": True,
        "needs_web_search": False,
        "risk_level": "medium",
        "recommended_models": ["deepseek", "qwen"],
        "agent_plan": ["retrieval", "domain_expert", "citation", "verification", "synthesis"],
        "reasoning": "loan eligibility question",
    }
)
DRAFT = (
    "To qualify you need a minimum credit score of 680 and a 20 percent down payment [1]."
)
VERIFY_PASS = json.dumps(
    {"verdict": "pass", "unsupported_claims": [], "contradictions": [], "suggestions": []}
)


async def test_full_pipeline_answers_with_citations(fixtures_dir, store, embedder):
    llm = FakeLLM([PLAN, DRAFT, VERIFY_PASS])
    pipeline = Pipeline(llm=llm, store=store, embedder=embedder)

    count = await pipeline.ingest_chunks(list(parse_vault(fixtures_dir / "vault")))
    assert count > 0

    answer = await pipeline.answer("What credit score do I need to qualify for the loan?")

    assert answer.plan.query_type == QueryType.finance
    assert answer.verification.verdict == Verdict.passed
    assert answer.citations, "every factual answer must carry citations"
    assert "References" in answer.text
    assert 'Obsidian note "Loan Requirements"' in answer.text
    assert "credit score of 680" in answer.text

    # The domain expert must have been grounded in retrieved context.
    expert_call = llm.calls[1]
    assert "Context:" in expert_call["messages"][1]["content"]
    assert "credit score of 680" in expert_call["messages"][1]["content"]


async def test_pipeline_revises_unsupported_draft(fixtures_dir, store, embedder):
    bad_draft = DRAFT + " Interest rates will definitely drop to 2 percent next year."
    verify_revise = json.dumps(
        {
            "verdict": "revise",
            "unsupported_claims": [
                "Interest rates will definitely drop to 2 percent next year."
            ],
            "contradictions": [],
            "suggestions": ["Remove the rate prediction."],
        }
    )
    revised = DRAFT + " No source in the knowledge base covers future interest rates."
    llm = FakeLLM([PLAN, bad_draft, verify_revise, revised])
    pipeline = Pipeline(llm=llm, store=store, embedder=embedder)
    await pipeline.ingest_chunks(list(parse_vault(fixtures_dir / "vault")))

    answer = await pipeline.answer("What credit score do I need, and where are rates going?")

    assert answer.verification.verdict == Verdict.revise
    assert "definitely drop" not in answer.text
    assert "No source" in answer.text
    assert len(llm.calls) == 4  # plan, draft, verify, revise


async def test_api_chat_and_upload(fixtures_dir, store, embedder, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from centurion.api import app as app_module

    llm = FakeLLM([PLAN, DRAFT, VERIFY_PASS])
    pipeline = Pipeline(llm=llm, store=store, embedder=embedder)
    await pipeline.ingest_chunks(list(parse_vault(fixtures_dir / "vault")))
    monkeypatch.setattr(app_module, "_pipeline", pipeline)
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))

    client = TestClient(app_module.app)
    assert client.get("/health").json()["status"] == "ok"

    resp = client.post("/chat", json={"query": "What credit score do I need?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["citations"]
    assert body["verdict"] == "pass"
    assert "References" in body["answer"]

    resp = client.post(
        "/upload",
        files={"file": ("Extra Note.md", b"# Rates\n\nThe posted rate is 4.9 percent.", "text/markdown")},
    )
    assert resp.status_code == 200
    assert resp.json()["chunks_indexed"] >= 1

    resp = client.post("/upload", files={"file": ("evil.exe", b"x", "application/octet-stream")})
    assert resp.status_code == 415
