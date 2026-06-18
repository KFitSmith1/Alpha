"""FastAPI application.

Endpoints:
  GET  /health           — liveness + config summary
  POST /chat             — ask a question, get an answer with citations
  POST /upload           — upload a .pdf/.md, mirror to S3, index it
  POST /ingest/vault     — (re)index the configured Obsidian vault
  POST /ingest/url       — scrape/crawl a URL via Firecrawl and index it
  GET  /                 — minimal chat UI (static/index.html)

Run:  uvicorn centurion.api.app:app --reload
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import __version__
from ..config import get_settings
from ..insforge import log_query, mirror_upload_to_s3, record_upload
from ..llm.router import OpenRouterClient
from ..pipeline import Pipeline
from ..storage import get_vector_store

logger = logging.getLogger(__name__)

app = FastAPI(title="Alpha Centurion", version=__version__)
_pipeline: Pipeline | None = None

STATIC_DIR = Path(__file__).parent / "static"


def get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline(llm=OpenRouterClient(), store=get_vector_store())
    return _pipeline


class ChatRequest(BaseModel):
    query: str
    top_k: int = 6


class ChatResponse(BaseModel):
    answer: str
    citations: list[dict]
    query_type: str
    verdict: str | None
    model_used: str


class IngestUrlRequest(BaseModel):
    url: str
    mode: str = "scrape"  # scrape | crawl
    limit: int | None = None


@app.get("/health")
async def health() -> dict:
    s = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "vector_store": s.vector_store,
        "embedding_provider": s.embedding_provider,
        "timezone": s.timezone,
        "s3_configured": s.s3_configured,
        "database_configured": bool(s.database_url),
        "firecrawl_configured": bool(s.firecrawl_api_key),
        "gbrain_configured": bool(s.gbrain_mcp_url and s.gbrain_token),
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    if not req.query.strip():
        raise HTTPException(400, "query must not be empty")
    answer = await get_pipeline().answer(req.query, top_k=req.top_k)
    log_query(None, req.query, answer)
    return ChatResponse(
        answer=answer.text,
        citations=[c.model_dump() for c in answer.citations],
        query_type=answer.plan.query_type.value if answer.plan else "general",
        verdict=answer.verification.verdict.value if answer.verification else None,
        model_used=answer.model_used,
    )


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    name = Path(file.filename or "upload").name
    if Path(name).suffix.lower() not in {".pdf", ".md"}:
        raise HTTPException(415, "Only .pdf and .md files are supported")
    upload_dir = Path(get_settings().upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / name
    dest.write_bytes(await file.read())

    s3_meta = mirror_upload_to_s3(dest, None)
    try:
        count = await get_pipeline().ingest_file(dest)
    except Exception as exc:
        raise HTTPException(422, f"Failed to ingest {name}: {exc}") from exc

    if s3_meta:
        record_upload(None, name, s3_meta[0], s3_meta[1], count)

    return {
        "file": name,
        "chunks_indexed": count,
        "s3_url": s3_meta[0] if s3_meta else None,
        "s3_key": s3_meta[1] if s3_meta else None,
    }


@app.post("/ingest/vault")
async def ingest_vault() -> dict:
    vault = get_settings().vault_path
    if not vault or not vault.exists():
        raise HTTPException(400, "OBSIDIAN_VAULT_PATH is not set or does not exist")
    count = await get_pipeline().ingest_vault(vault)
    return {"vault": str(vault), "chunks_indexed": count}


@app.post("/ingest/url")
async def ingest_url(req: IngestUrlRequest) -> dict:
    from ..tools.firecrawl import firecrawl_enabled

    if not firecrawl_enabled():
        raise HTTPException(
            503,
            "FIRECRAWL_API_KEY is not set — configure Firecrawl for web crawling",
        )
    if req.mode not in {"scrape", "crawl"}:
        raise HTTPException(400, "mode must be 'scrape' or 'crawl'")
    if not req.url.strip():
        raise HTTPException(400, "url must not be empty")
    try:
        count = await get_pipeline().ingest_url(req.url.strip(), mode=req.mode, limit=req.limit)
    except Exception as exc:
        raise HTTPException(422, f"Failed to ingest {req.url}: {exc}") from exc
    return {"url": req.url, "mode": req.mode, "chunks_indexed": count}


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
