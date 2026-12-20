"""Tests for centralized model pricing, token estimation, and baseline savings math."""

from __future__ import annotations

import pytest

from app.core.schemas import ModelTier
from app.llm.providers import MODEL_PRICING_PER_1M, calculate_cost_usd
from app.router.pricing import (
    MODEL_PRICING_PER_1K,
    calculate_baseline_cost,
    calculate_cost,
    calculate_savings,
    estimate_request_cost,
    estimate_tokens,
    get_pricing,
)


def test_pricing_table_matches_stage0_rates() -> None:
    for model, (in_1m, out_1m) in MODEL_PRICING_PER_1M.items():
        assert model in MODEL_PRICING_PER_1K
        entry = MODEL_PRICING_PER_1K[model]
        assert entry.prompt_usd_per_1k == pytest.approx(in_1m / 1000.0, rel=1e-6)
        assert entry.completion_usd_per_1k == pytest.approx(out_1m / 1000.0, rel=1e-6)


def test_calculate_cost_matches_stage0_helper() -> None:
    for model, tier in [
        ("llama-3.1-8b-instant", ModelTier.SMALL),
        ("meta/llama-3.1-70b-instruct", ModelTier.MID),
        ("claude-3-5-sonnet-latest", ModelTier.LARGE),
    ]:
        actual = calculate_cost(1500, 800, model=model, tier=tier)
        expected = calculate_cost_usd(model, 1500, 800, tier)
        assert actual == pytest.approx(expected, abs=1e-8)


def test_calculate_cost_unknown_model_uses_tier_default() -> None:
    pricing = get_pricing(model="custom-unlisted-model", tier=ModelTier.MID)
    assert pricing.provider == "nvidia_nim"
    assert pricing.tier == ModelTier.MID
    cost = calculate_cost(1000, 1000, model="custom-unlisted-model", tier=ModelTier.MID)
    assert cost == pytest.approx(0.00035 + 0.00040, abs=1e-8)


def test_calculate_baseline_cost_always_uses_large_tier() -> None:
    small_cost = calculate_cost(2000, 1000, tier=ModelTier.SMALL)
    mid_cost = calculate_cost(2000, 1000, tier=ModelTier.MID)
    baseline = calculate_baseline_cost(2000, 1000)
    # Claude 3.5 Sonnet: $0.003/1K in, $0.015/1K out -> 2*0.003 + 1*0.015 = $0.021
    assert baseline == pytest.approx(0.021, abs=1e-8)
    assert baseline > mid_cost > small_cost


def test_calculate_savings_normal_zero_and_negative_clamping() -> None:
    savings_usd, savings_pct = calculate_savings(0.0021, 0.021)
    assert savings_usd == pytest.approx(0.0189, abs=1e-8)
    assert savings_pct == pytest.approx(90.0, abs=1e-2)

    zero_usd, zero_pct = calculate_savings(0.0, 0.0)
    assert zero_usd == 0.0
    assert zero_pct == 0.0

    # Actual exceeding baseline clamps safely to 0.0 for schema non-negativity.
    clamped_usd, clamped_pct = calculate_savings(0.05, 0.02)
    assert clamped_usd == 0.0
    assert clamped_pct == 0.0


def test_estimate_tokens_and_request_cost_monotonic() -> None:
    assert estimate_tokens("") == 0
    short_tokens = estimate_tokens("Hello world")
    long_tokens = estimate_tokens("Distributed architecture design " * 40)
    assert short_tokens > 0
    assert long_tokens > short_tokens

    small_est = estimate_request_cost("Explain async programming", ModelTier.SMALL)
    mid_est = estimate_request_cost("Explain async programming", ModelTier.MID)
    large_est = estimate_request_cost("Explain async programming", ModelTier.LARGE)
    assert large_est > mid_est > small_est > 0.0
