"""Model registry and routing policy.

Priority chain (per system design): Qwen -> DeepSeek -> Kimi -> Claude -> GPT.
All models are reached through OpenRouter, which handles provider-level
fallbacks; this registry handles *model-level* fallbacks and role selection.

OpenRouter model IDs drift as providers update their catalogs — verify the
slugs on https://openrouter.ai/models and adjust via env/config if needed.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..models import QueryType


@dataclass(frozen=True)
class ModelSpec:
    id: str  # OpenRouter slug
    role: str  # primary | reasoning | agentic | fallback
    license: str = ""
    context_window: int = 0
    # USD per million tokens, for budget planning
    input_cost_per_m: float = 0.0
    output_cost_per_m: float = 0.0
    notes: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "qwen": ModelSpec(
        id="qwen/qwen3-235b-a22b-2507",
        role="primary",
        license="Apache-2.0",
        context_window=262_144,
        notes="Default for RAG answering/synthesis; long context, agentic-friendly.",
    ),
    "deepseek": ModelSpec(
        id="deepseek/deepseek-r1",
        role="reasoning",
        license="MIT",
        context_window=163_840,
        input_cost_per_m=0.7,
        output_cost_per_m=2.5,
        notes="Step-by-step reasoning, math/logic, verification passes. Full R1 — "
        "supports response_format/structured-outputs (the r1-distill-llama-70b "
        "variant does not, which breaks json_mode calls).",
    ),
    "kimi": ModelSpec(
        id="moonshotai/kimi-k2-0905",
        role="agentic",
        license="Modified MIT",
        context_window=262_144,
        input_cost_per_m=0.6,
        output_cost_per_m=2.5,
        notes="1T-param MoE; complex coding and long-horizon agent tasks. API only "
        "(self-hosting needs >=4x H100 80GB even in INT4). The base kimi-k2 slug "
        "does not support structured-outputs; the -0905 revision does.",
    ),
    "claude": ModelSpec(
        id="anthropic/claude-sonnet-4.6",
        role="fallback",
        notes="High-quality fallback when open models fail or quality is insufficient.",
    ),
    "gpt": ModelSpec(
        id="openai/gpt-4o",
        role="fallback",
        notes="Last-resort fallback.",
    ),
}

# Global priority order used when a role-specific model fails.
PRIORITY: list[str] = ["qwen", "deepseek", "kimi", "claude", "gpt"]

# Which model leads for each query type; the rest of PRIORITY follows as fallback.
ROLE_BY_QUERY_TYPE: dict[QueryType, str] = {
    QueryType.coding: "kimi",
    QueryType.research: "deepseek",
    QueryType.business: "deepseek",
    QueryType.finance: "deepseek",
    QueryType.fitness: "deepseek",
    QueryType.religion: "deepseek",
    QueryType.history: "deepseek",
    QueryType.metaphysics: "deepseek",
    QueryType.marketing: "deepseek",
    QueryType.law: "deepseek",
    QueryType.medicine: "deepseek",
    QueryType.general: "deepseek",
}


def models_for(query_type: QueryType = QueryType.general) -> list[str]:
    """Ordered OpenRouter model IDs to try for a query type (leader + fallbacks)."""
    leader = ROLE_BY_QUERY_TYPE.get(query_type, "qwen")
    order = [leader] + [k for k in PRIORITY if k != leader]
    return [MODEL_REGISTRY[k].id for k in order]
