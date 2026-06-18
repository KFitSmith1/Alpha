"""End-to-end RAG pipeline.

Flow per query (orchestrated by the Hermes plan):
  1. Hermes coordinator classifies the query and plans the run.
  2. Retrieval agent pulls hybrid (dense + BM25) results; web search is
     appended only when the plan asks for it and a key is configured.
  3. A domain expert drafts an answer from the numbered context, citing [n].
  4. The citation agent maps markers to sources.
  5. The verification agent checks for unsupported claims/contradictions.
  6. The synthesiser revises if needed and appends the reference list.
"""
from __future__ import annotations

import logging
from pathlib import Path

from .agents import (
    CitationAgent,
    DomainExpertAgent,
    HermesCoordinator,
    Synthesizer,
    VerificationAgent,
)
from .embeddings import Embedder, get_embedder
from .ingestion import parse_markdown_note, parse_pdf, parse_vault
from .llm.router import LLMClient
from .models import Answer, Chunk
from .retrieval.hybrid import HybridRetriever
from .storage.base import VectorStore
from .integrations.gbrain import gbrain_enabled, gbrain_retrieve, merge_retrieved
from .models import RetrievedChunk
from .tools.firecrawl import (
    _page_to_chunks,
    crawl_site,
    firecrawl_enabled,
    scrape_url,
    search_web,
)
from .tools.web_search import search_enabled, web_search

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, llm: LLMClient, store: VectorStore, embedder: Embedder | None = None):
        self.llm = llm
        self.store = store
        self.embedder = embedder or get_embedder()
        self.retriever = HybridRetriever(store, self.embedder)
        self.coordinator = HermesCoordinator(llm)
        self.expert = DomainExpertAgent(llm)
        self.citation = CitationAgent()
        self.verifier = VerificationAgent(llm)
        self.synthesizer = Synthesizer(llm)

    # ---------- ingestion ----------

    async def ingest_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        # Re-ingestion: drop stale chunks of the same files first.
        for file_name in {c.metadata.file_name for c in chunks}:
            await self.store.delete_by_file(file_name)
        vectors = await self.embedder.embed([c.text for c in chunks])
        await self.store.upsert(chunks, vectors)
        self.retriever.mark_stale()
        return len(chunks)

    async def ingest_file(self, path: Path, vault_root: Path | None = None) -> int:
        suffix = path.suffix.lower()
        if suffix == ".md":
            chunks = parse_markdown_note(path, vault_root)
        elif suffix == ".pdf":
            chunks = parse_pdf(path)
        else:
            raise ValueError(f"Unsupported file type: {suffix} (supported: .md, .pdf)")
        return await self.ingest_chunks(chunks)

    async def ingest_vault(self, vault_root: Path) -> int:
        return await self.ingest_chunks(list(parse_vault(vault_root)))

    async def ingest_url(self, url: str, *, mode: str = "scrape", limit: int | None = None) -> int:
        """Crawl or scrape a URL via Firecrawl and index the resulting chunks."""
        from .config import get_settings

        s = get_settings()
        if mode == "crawl":
            chunks = await crawl_site(url, limit=limit or s.firecrawl_crawl_limit)
        else:
            chunks = await scrape_url(url)
        return await self.ingest_chunks(chunks)

    # ---------- answering ----------

    async def answer(self, query: str, top_k: int = 6) -> Answer:
        plan = await self.coordinator.plan(query)

        results: list = []
        local: list = []
        gbrain: list = []
        if plan.sources_required and "retrieval" in plan.agent_plan:
            local = await self.retriever.retrieve(query, top_k=top_k)
        if gbrain_enabled() and (
            plan.needs_gbrain or (plan.sources_required and "retrieval" in plan.agent_plan)
        ):
            from .config import get_settings

            gbrain = await gbrain_retrieve(query, top_k=get_settings().gbrain_top_k)
        if local or gbrain:
            results = merge_retrieved(local, gbrain, top_k=top_k) if gbrain else local
        if plan.needs_web_search:
            web_results = await self._web_results(query, top_k=top_k)
            results = merge_retrieved(results, web_results, top_k=top_k * 2) if results else web_results

        draft, model_used = await self.expert.answer(query, results, plan.query_type)
        citations, _ = self.citation.map_citations(draft, results)

        verification = None
        if "verification" in plan.agent_plan:
            verification = await self.verifier.verify(query, draft, results)

        final = await self.synthesizer.synthesize(
            query, draft, citations, verification, plan.query_type
        )
        return Answer(
            text=final,
            citations=citations,
            plan=plan,
            verification=verification,
            model_used=model_used,
            retrieved=results,
        )

    async def _web_results(self, query: str, *, top_k: int = 4) -> list[RetrievedChunk]:
        """Live web context: Brave snippets, enriched with Firecrawl full pages when available."""
        out: list[RetrievedChunk] = []
        if search_enabled():
            out = await web_search(query, top_k=top_k)
        elif firecrawl_enabled():
            try:
                hits = await search_web(query, top_k=top_k)
                for i, hit in enumerate(hits):
                    for chunk in _page_to_chunks(hit if isinstance(hit, dict) else {"markdown": str(hit)}):
                        out.append(
                            RetrievedChunk(
                                chunk=chunk,
                                score=1.0 - i * 0.05,
                                retriever="firecrawl",
                            )
                        )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Firecrawl search failed (%s)", exc)

        if firecrawl_enabled() and out:
            enriched: list[RetrievedChunk] = list(out)
            seen_urls: set[str] = set()
            for item in out[:3]:
                url = item.chunk.metadata.url
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                try:
                    for j, chunk in enumerate((await scrape_url(url))[:3]):
                        enriched.append(
                            RetrievedChunk(
                                chunk=chunk,
                                score=item.score - 0.05 - j * 0.01,
                                retriever="firecrawl",
                            )
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Firecrawl enrich failed for %s (%s)", url, exc)
            return enriched
        return out
