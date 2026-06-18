from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from centurion.embeddings import HashEmbedder  # noqa: E402
from centurion.storage.memory import MemoryVectorStore  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


class FakeLLM:
    """Scripted LLM: returns queued responses, recording every call.
    Always reports the first requested model as the one 'used'."""

    def __init__(self, responses: list[str] | None = None):
        self.responses = list(responses or [])
        self.calls: list[dict] = []

    def queue(self, *responses: str) -> "FakeLLM":
        self.responses.extend(responses)
        return self

    async def complete(self, messages, models, *, temperature=0.2, max_tokens=2048,
                       json_mode=False):
        self.calls.append(
            {"messages": messages, "models": models, "json_mode": json_mode}
        )
        if not self.responses:
            raise AssertionError("FakeLLM ran out of queued responses")
        return self.responses.pop(0), models[0]


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder(dim=128)


@pytest.fixture
def store() -> MemoryVectorStore:
    return MemoryVectorStore()
