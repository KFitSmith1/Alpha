from pathlib import Path

from centurion.ingestion import parse_vault
from centurion.retrieval import BM25Index
from centurion.retrieval.hybrid import HybridRetriever, assemble_context


async def _indexed_retriever(fixtures_dir: Path, store, embedder) -> HybridRetriever:
    chunks = list(parse_vault(fixtures_dir / "vault"))
    vectors = await embedder.embed([c.text for c in chunks])
    await store.upsert(chunks, vectors)
    return HybridRetriever(store, embedder)


async def test_bm25_finds_exact_terms(fixtures_dir, store, embedder):
    chunks = list(parse_vault(fixtures_dir / "vault"))
    index = BM25Index()
    index.build(chunks)
    results = index.search("minimum credit score 680")
    assert results
    assert "credit score of 680" in results[0].chunk.text


async def test_hybrid_retrieval_ranks_relevant_chunk_first(fixtures_dir, store, embedder):
    retriever = await _indexed_retriever(fixtures_dir, store, embedder)
    results = await retriever.retrieve("what credit score do I need for the loan?", top_k=3)
    assert results
    assert results[0].retriever == "fused"
    assert "credit score" in results[0].chunk.text


async def test_context_assembly_numbers_match_citation_indices(fixtures_dir, store, embedder):
    retriever = await _indexed_retriever(fixtures_dir, store, embedder)
    results = await retriever.retrieve("protein target", top_k=2)
    ctx = assemble_context(results)
    assert ctx.startswith("[1] ")
    assert "[2] " in ctx
    assert results[0].chunk.citation_label() in ctx


async def test_reingestion_replaces_old_chunks(fixtures_dir, store, embedder, tmp_path):
    from centurion.pipeline import Pipeline

    note = tmp_path / "Note.md"
    note.write_text("# A\n\nOld fact: the rate is 5 percent.")
    pipeline = Pipeline(llm=None, store=store, embedder=embedder)
    await pipeline.ingest_file(note)

    note.write_text("# A\n\nNew fact: the rate is 7 percent.")
    await pipeline.ingest_file(note)

    texts = [c.text for c in await store.all_chunks()]
    assert any("7 percent" in t for t in texts)
    assert not any("5 percent" in t for t in texts)
