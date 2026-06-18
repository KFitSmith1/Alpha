"""Obsidian vault / upload-folder watcher.

Re-indexes notes and documents as they are created or modified. Requires the
`watch` extra (watchdog): pip install "alpha-centurion[watch]"
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

WATCHED_SUFFIXES = {".md", ".pdf"}
DEBOUNCE_SECONDS = 2.0


class VaultWatcher:
    """Debounced filesystem watcher feeding changed files into the pipeline."""

    def __init__(self, pipeline, roots: list[Path]):
        self.pipeline = pipeline
        self.roots = [r for r in roots if r and r.exists()]
        self._pending: set[Path] = set()
        self._lock = asyncio.Lock()

    async def run(self) -> None:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer

        loop = asyncio.get_running_loop()
        watcher = self

        class Handler(FileSystemEventHandler):
            def on_any_event(self, event):
                if event.is_directory:
                    return
                path = Path(getattr(event, "dest_path", "") or event.src_path)
                if path.suffix.lower() in WATCHED_SUFFIXES:
                    loop.call_soon_threadsafe(watcher._pending.add, path)

        observer = Observer()
        for root in self.roots:
            observer.schedule(Handler(), str(root), recursive=True)
            logger.info("watching %s", root)
        observer.start()
        try:
            while True:
                await asyncio.sleep(DEBOUNCE_SECONDS)
                await self._flush()
        finally:
            observer.stop()
            observer.join()

    async def _flush(self) -> None:
        async with self._lock:
            pending, self._pending = self._pending, set()
        for path in pending:
            try:
                if not path.exists():
                    await self.pipeline.store.delete_by_file(path.name)
                    self.pipeline.retriever.mark_stale()
                    logger.info("removed %s from index", path.name)
                    continue
                vault_root = next((r for r in self.roots if path.is_relative_to(r)), None)
                count = await self.pipeline.ingest_file(path, vault_root)
                logger.info("re-indexed %s (%d chunks)", path.name, count)
            except Exception:  # noqa: BLE001 — keep watching on bad files
                logger.exception("failed to ingest %s", path)
