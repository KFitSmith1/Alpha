"""Tests for Firecrawl web crawling helpers (mocked HTTP)."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from centurion.config import get_settings
from centurion.tools.firecrawl import _page_to_chunks, crawl_site, scrape_url


def test_page_to_chunks_splits_markdown():
    page = {
        "metadata": {"sourceURL": "https://example.com/doc", "title": "Example Doc"},
        "markdown": "First paragraph with enough text to pass the minimum chunk size threshold for the chunker module.\n\nSecond paragraph also long enough to be kept as its own chunk in the output list.",
    }
    chunks = _page_to_chunks(page)
    assert len(chunks) >= 1
    assert chunks[0].metadata.url == "https://example.com/doc"
    assert chunks[0].metadata.title == "Example Doc"
    assert chunks[0].metadata.properties["crawler"] == "firecrawl"


@pytest.mark.asyncio
async def test_scrape_url(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    get_settings.cache_clear()

    mock_response = MagicMock()
    mock_response.json.return_value = {
        "success": True,
        "data": {
            "markdown": "Scraped content that is long enough to become a valid chunk for indexing in the vector store.",
            "metadata": {"sourceURL": "https://example.com", "title": "Example"},
        },
    }
    mock_response.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("centurion.tools.firecrawl.httpx.AsyncClient", return_value=mock_client):
        chunks = await scrape_url("https://example.com")

    assert chunks
    assert "Scraped content" in chunks[0].text


@pytest.mark.asyncio
async def test_crawl_site_polls_until_complete(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    get_settings.cache_clear()

    start_resp = MagicMock()
    start_resp.json.return_value = {
        "success": True,
        "url": "https://api.firecrawl.dev/v1/crawl/job-1",
    }
    start_resp.raise_for_status = MagicMock()

    pending_resp = MagicMock()
    pending_resp.json.return_value = {"status": "scraping"}
    pending_resp.raise_for_status = MagicMock()

    done_resp = MagicMock()
    done_resp.json.return_value = {
        "status": "completed",
        "data": [
            {
                "markdown": "Crawled page one with sufficient text length for chunking purposes in the pipeline.",
                "metadata": {"sourceURL": "https://example.com/a", "title": "Page A"},
            }
        ],
    }
    done_resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=start_resp)
    mock_client.get = AsyncMock(side_effect=[pending_resp, done_resp])
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("centurion.tools.firecrawl.httpx.AsyncClient", return_value=mock_client):
        with patch("centurion.tools.firecrawl.asyncio.sleep", new=AsyncMock()):
            chunks = await crawl_site("https://example.com", limit=5)

    assert chunks
    assert "Crawled page one" in chunks[0].text
