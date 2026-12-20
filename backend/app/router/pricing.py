"""Centralized LLM pricing table and cost calculation utilities.

Provides per-1K prompt/completion USD rates aligned with Stage 0's
`app.llm.providers.MODEL_PRICING_PER_1M` table across all three AgentForge tiers:
- `small`: Groq (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`)
- `mid`: NVIDIA NIM (`meta/llama-3.1-70b-instruct`, `meta/llama-3.1-8b-instruct`)
- `large`: Anthropic Claude (`claude-3-5-sonnet-latest`, `claude-3-5-haiku-latest`,
  `claude-sonnet-4-20250514`)

Includes token estimation helpers, exact per-request cost math, and
always-largest-model baseline cost math for router savings analytics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.core.schemas import ModelTier
from app.llm.providers import MODEL_PRICING_PER_1M

DEFAULT_BASELINE_TIER: ModelTier = ModelTier.LARGE
DEFAULT_BASELINE_MODEL: str = "claude-3-5-sonnet-latest"


@dataclass(frozen=True)
class ModelPricing:
    """Per-1K token USD pricing entry for a concrete LLM model."""

    provider: str
    tier: ModelTier
    model: str
    prompt_usd_per_1k: float
    completion_usd_per_1k: float

    @property
    def prompt_usd_per_1m(self) -> float:
        """Equivalent input rate per 1M tokens."""
        return round(self.prompt_usd_per_1k * 1000.0, 6)

    @property
    def completion_usd_per_1m(self) -> float:
        """Equivalent output rate per 1M tokens."""
        return round(self.completion_usd_per_1k * 1000.0, 6)


TIER_TO_PROVIDER: dict[ModelTier, str] = {
    ModelTier.SMALL: "groq",
    ModelTier.MID: "nvidia_nim",
    ModelTier.LARGE: "anthropic",
}

TIER_DEFAULT_MODELS: dict[ModelTier, str] = {
    ModelTier.SMALL: "llama-3.1-8b-instant",
    ModelTier.MID: "meta/llama-3.1-70b-instruct",
    ModelTier.LARGE: "claude-3-5-sonnet-latest",
}


def _model_provider_and_tier(model: str) -> tuple[str, ModelTier]:
    if model.startswith("claude"):
        return ("anthropic", ModelTier.LARGE)
    if model.startswith("meta/"):
        return ("nvidia_nim", ModelTier.MID)
    return ("groq", ModelTier.SMALL)


# Centralized pricing table derived from Stage 0 MODEL_PRICING_PER_1M (USD per 1K tokens).
MODEL_PRICING_PER_1K: dict[str, ModelPricing] = {
    model: ModelPricing(
        provider=_model_provider_and_tier(model)[0],
        tier=_model_provider_and_tier(model)[1],
        model=model,
        prompt_usd_per_1k=round(in_per_1m / 1000.0, 8),
        completion_usd_per_1k=round(out_per_1m / 1000.0, 8),
    )
    for model, (in_per_1m, out_per_1m) in MODEL_PRICING_PER_1M.items()
}

TIER_DEFAULT_PRICING_PER_1K: dict[ModelTier, ModelPricing] = {
    ModelTier.SMALL: MODEL_PRICING_PER_1K["llama-3.1-8b-instant"],
    ModelTier.MID: MODEL_PRICING_PER_1K["meta/llama-3.1-70b-instruct"],
    ModelTier.LARGE: MODEL_PRICING_PER_1K["claude-3-5-sonnet-latest"],
}


def get_pricing(model: str | None = None, tier: ModelTier = ModelTier.SMALL) -> ModelPricing:
    """Resolve `ModelPricing` for an explicit model name, falling back to tier defaults."""
    if model and model in MODEL_PRICING_PER_1K:
        return MODEL_PRICING_PER_1K[model]
    default = TIER_DEFAULT_PRICING_PER_1K[tier]
    if model:
        return ModelPricing(
            provider=TIER_TO_PROVIDER.get(tier, default.provider),
            tier=tier,
            model=model,
            prompt_usd_per_1k=default.prompt_usd_per_1k,
            completion_usd_per_1k=default.completion_usd_per_1k,
        )
    return default


def calculate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    model: str | None = None,
    tier: ModelTier = ModelTier.SMALL,
) -> float:
    """Calculate exact USD cost for a request rounded to 8 decimal places."""
    safe_prompt = max(0, int(prompt_tokens))
    safe_completion = max(0, int(completion_tokens))
    pricing = get_pricing(model=model, tier=tier)
    cost = (
        (safe_prompt / 1000.0) * pricing.prompt_usd_per_1k
        + (safe_completion / 1000.0) * pricing.completion_usd_per_1k
    )
    return round(cost, 8)


def calculate_baseline_cost(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    baseline_model: str | None = DEFAULT_BASELINE_MODEL,
    baseline_tier: ModelTier = DEFAULT_BASELINE_TIER,
) -> float:
    """Calculate hypothetical USD cost if the request ran on the largest model."""
    return calculate_cost(
        prompt_tokens,
        completion_tokens,
        model=baseline_model,
        tier=baseline_tier,
    )


def calculate_savings(actual_cost_usd: float, baseline_cost_usd: float) -> tuple[float, float]:
    """Return `(savings_usd, savings_pct)` comparing actual spend vs baseline spend.

    `savings_usd` is clamped to `>= 0.0` so negative savings from oversized overrides
    do not violate `CostSummary`'s non-negative contract.
    """
    savings_usd = max(0.0, round(baseline_cost_usd - actual_cost_usd, 8))
    if baseline_cost_usd <= 0.0:
        return (0.0, 0.0)
    savings_pct = round((savings_usd / baseline_cost_usd) * 100.0, 2)
    return (savings_usd, min(100.0, max(0.0, savings_pct)))


def estimate_tokens(text: str) -> int:
    """Estimate token count quickly without loading a heavy tokenizer."""
    stripped = text.strip()
    if not stripped:
        return 0
    char_estimate = math.ceil(len(stripped) / 4.0)
    word_estimate = math.ceil(len(stripped.split()) * 1.3)
    return max(1, round((char_estimate + word_estimate) / 2.0))


def estimate_request_cost(
    prompt: str,
    tier: ModelTier,
    *,
    model: str | None = None,
    expected_completion_ratio: float = 0.6,
) -> float:
    """Estimate USD cost for routing previews given prompt text and target tier."""
    prompt_tokens = estimate_tokens(prompt)
    base_completion = max(32, math.ceil(prompt_tokens * max(0.1, expected_completion_ratio)))
    return calculate_cost(prompt_tokens, base_completion, model=model, tier=tier)
