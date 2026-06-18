"""CLI: python -m centurion <command>

  ingest <path>      Index a file (.md/.pdf), or a directory/vault recursively
  crawl <url>        Scrape or crawl a URL via Firecrawl (requires FIRECRAWL_API_KEY)
  ask "<question>"   Ask a question against the index
  watch              Watch the vault + upload dir, re-indexing on change
  serve              Run the API + chat UI (uvicorn)
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from .config import get_settings
from .llm.router import OpenRouterClient
from .pipeline import Pipeline
from .storage import get_vector_store


def _pipeline() -> Pipeline:
    return Pipeline(llm=OpenRouterClient(), store=get_vector_store())


async def _ingest(path: Path) -> None:
    p = _pipeline()
    if path.is_dir():
        count = await p.ingest_vault(path)
    else:
        count = await p.ingest_file(path)
    print(f"Indexed {count} chunks from {path}")


async def _ask(question: str) -> None:
    answer = await _pipeline().answer(question)
    print(answer.text)
    if answer.verification:
        print(f"\n[verification: {answer.verification.verdict.value}]")


async def _watch() -> None:
    from .ingestion.watcher import VaultWatcher

    s = get_settings()
    roots = [r for r in (s.vault_path, Path(s.upload_dir)) if r]
    await VaultWatcher(_pipeline(), roots).run()


async def _crawl(url: str, mode: str = "scrape", limit: int | None = None) -> None:
    from .tools.firecrawl import firecrawl_enabled

    if not firecrawl_enabled():
        print("FIRECRAWL_API_KEY is not set. Get a key at https://firecrawl.dev")
        sys.exit(1)
    count = await _pipeline().ingest_url(url, mode=mode, limit=limit)
    print(f"Indexed {count} chunks from {url} ({mode})")


def main() -> None:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)
    cmd, rest = args[0], args[1:]
    if cmd == "ingest" and rest:
        asyncio.run(_ingest(Path(rest[0]).expanduser()))
    elif cmd == "crawl" and rest:
        mode = "scrape"
        limit = None
        url = rest[0]
        if "--mode" in rest:
            mode = rest[rest.index("--mode") + 1]
        if "--limit" in rest:
            limit = int(rest[rest.index("--limit") + 1])
        asyncio.run(_crawl(url, mode=mode, limit=limit))
    elif cmd == "ask" and rest:
        asyncio.run(_ask(" ".join(rest)))
    elif cmd == "watch":
        asyncio.run(_watch())
    elif cmd == "serve":
        import uvicorn

        uvicorn.run("centurion.api.app:app", host="0.0.0.0", port=8000)
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
