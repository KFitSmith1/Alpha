"""OpenRouter client with model-level fallback, via the OpenAI SDK.

OpenRouter is the single API endpoint for every model. We pass an ordered
list of model IDs; if a call fails (provider outage, rate limit, context
overflow) we fall through to the next model in the chain.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

from ..config import get_settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """All models in the fallback chain failed."""


class LLMClient(Protocol):
    """Minimal interface agents depend on — lets tests inject a fake."""

    async def complete(
        self,
        messages: list[dict[str, str]],
        models: list[str],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> tuple[str, str]:
        """Returns (text, model_id_used)."""
        ...


class OpenRouterClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        from openai import AsyncOpenAI  # lazy: keeps offline tests dependency-light

        s = get_settings()
        headers = {}
        if s.openrouter_site_url:
            headers["HTTP-Referer"] = s.openrouter_site_url
        if s.openrouter_app_name:
            headers["X-Title"] = s.openrouter_app_name
        self._client = AsyncOpenAI(
            api_key=api_key or s.openrouter_api_key,
            base_url=base_url or s.openrouter_base_url,
            default_headers=headers or None,
        )

    async def complete(
        self,
        messages: list[dict[str, str]],
        models: list[str],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> tuple[str, str]:
        if not models:
            raise LLMError("No models supplied")
        errors: list[str] = []
        for model in models:
            try:
                kwargs: dict[str, Any] = {}
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = await self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                )
                text = resp.choices[0].message.content or ""
                if not text.strip():
                    raise ValueError("empty completion")
                return text, model
            except Exception as exc:  # noqa: BLE001 — fall through the chain
                logger.warning("model %s failed: %s", model, exc)
                errors.append(f"{model}: {exc}")
        raise LLMError("All models failed:\n" + "\n".join(errors))


def parse_json_response(text: str) -> dict[str, Any]:
    """Tolerant JSON extraction: handles fenced code blocks and leading prose."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            return json.loads(brace.group(0))
        raise
