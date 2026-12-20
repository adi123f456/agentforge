"""Tests for RouterService routing table, fallback chains, circuit breaker, and cost analytics."""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.core.database import InMemoryDatabase
from app.core.schemas import (
    DifficultyLevel,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    ModelTier,
    TokenUsage,
    utc_now,
)
from app.llm.base import LLMClient, LLMProvider, ProviderError
from app.router.pricing import calculate_baseline_cost, calculate_cost
from app.router.service import (
    FALLBACK_CHAINS,
    ProviderHealthTracker,
    RouterService,
)


class _FakeProvider(LLMProvider):
    def __init__(
        self,
        *,
        provider_name: str,
        tier: ModelTier,
        default_model: str,
        configured: bool = True,
        fail_with: ProviderError | None = None,
        latency_ms: float = 25.0,
        prompt_tokens: int = 100,
        completion_tokens: int = 50,
    ) -> None:
        self.provider_name = provider_name
        self.tier = tier
        self.default_model = default_model
        self._configured = configured
        self.fail_with = fail_with
        self.latency_ms = latency_ms
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.call_count = 0

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.call_count += 1
        if self.fail_with is not None:
            raise self.fail_with
        cost = calculate_cost(
            self.prompt_tokens,
            self.completion_tokens,
            model=self.default_model,
            tier=self.tier,
        )
        return LLMResponse(
            content=f"response from {self.provider_name}",
            tier=self.tier,
            provider=self.provider_name,
            model=self.default_model,
            usage=TokenUsage(
                prompt_tokens=self.prompt_tokens,
                completion_tokens=self.completion_tokens,
                total_tokens=self.prompt_tokens + self.completion_tokens,
            ),
            cost_usd=cost,
            latency_ms=self.latency_ms,
        )


def _make_service(
    *,
    small: _FakeProvider | None = None,
    mid: _FakeProvider | None = None,
    large: _FakeProvider | None = None,
    failure_threshold: int = 2,
) -> tuple[RouterService, InMemoryDatabase, dict[ModelTier, _FakeProvider]]:
    providers: dict[ModelTier, _FakeProvider] = {
        ModelTier.SMALL: small
        or _FakeProvider(
            provider_name="groq",
            tier=ModelTier.SMALL,
            default_model="llama-3.1-8b-instant",
        ),
        ModelTier.MID: mid
        or _FakeProvider(
            provider_name="nvidia_nim",
            tier=ModelTier.MID,
            default_model="meta/llama-3.1-70b-instruct",
        ),
        ModelTier.LARGE: large
        or _FakeProvider(
            provider_name="anthropic",
            tier=ModelTier.LARGE,
            default_model="claude-3-5-sonnet-latest",
        ),
    }
    db = InMemoryDatabase()
    tracker = ProviderHealthTracker(failure_threshold=failure_threshold, cooldown_seconds=60.0)
    service = RouterService(llm_client=LLMClient(providers), db=db, health_tracker=tracker)
    return service, db, providers


@pytest.mark.asyncio
async def test_routing_table_maps_difficulties_and_fallback_chains() -> None:
    service, _, _ = _make_service()

    easy = await service.route_prompt("Hello, what is Python?")
    assert easy.difficulty == DifficultyLevel.SIMPLE
    assert easy.selected_tier == ModelTier.SMALL
    assert easy.provider == "groq"
    assert easy.fallback_chain == FALLBACK_CHAINS[ModelTier.SMALL] == [ModelTier.MID, ModelTier.LARGE]

    med = await service.route_prompt(
        "Compare SQL and NoSQL databases for an e-commerce app, analyzing pros and cons and summarizing query patterns."
    )
    assert med.difficulty == DifficultyLevel.MODERATE
    assert med.selected_tier == ModelTier.MID
    assert med.provider == "nvidia_nim"
    assert med.fallback_chain == FALLBACK_CHAINS[ModelTier.MID] == [ModelTier.SMALL, ModelTier.LARGE]

    hard = await service.route_prompt(
        "Design a distributed microservice architecture with consensus, deadlock prevention, "
        "security audit, threat model, and trade-offs step-by-step with strict JSON schema output."
    )
    assert hard.difficulty == DifficultyLevel.COMPLEX
    assert hard.selected_tier == ModelTier.LARGE
    assert hard.provider == "anthropic"
    assert hard.fallback_chain == FALLBACK_CHAINS[ModelTier.LARGE] == [ModelTier.MID, ModelTier.SMALL]


@pytest.mark.asyncio
async def test_preferred_tier_override_honored() -> None:
    service, _, _ = _make_service()
    decision = await service.route_prompt("Hi!", preferred_tier=ModelTier.LARGE)
    assert decision.difficulty == DifficultyLevel.SIMPLE
    assert decision.selected_tier == ModelTier.LARGE
    assert decision.provider == "anthropic"
    assert decision.confidence == 1.0
    assert decision.fallback_chain == [ModelTier.MID, ModelTier.SMALL]
    assert "preferred_tier" in decision.reason


@pytest.mark.asyncio
async def test_execute_with_fallback_recovers_and_logs_cost() -> None:
    failing_large = _FakeProvider(
        provider_name="anthropic",
        tier=ModelTier.LARGE,
        default_model="claude-3-5-sonnet-latest",
        fail_with=ProviderError("upstream 503", provider="anthropic", status_code=503, retryable=True),
    )
    healthy_mid = _FakeProvider(
        provider_name="nvidia_nim",
        tier=ModelTier.MID,
        default_model="meta/llama-3.1-70b-instruct",
        prompt_tokens=200,
        completion_tokens=100,
        latency_ms=42.5,
    )
    service, db, providers = _make_service(large=failing_large, mid=healthy_mid)

    request = LLMRequest(
        tier=ModelTier.LARGE,
        messages=[LLMMessage(role="user", content="Design a distributed architecture with threat model and concurrency.")],
    )
    response, decision = await service.execute_with_fallback(request, user_id="user-1")

    assert providers[ModelTier.LARGE].call_count == 1
    assert providers[ModelTier.MID].call_count == 1
    assert response.tier == ModelTier.MID
    assert response.provider == "nvidia_nim"
    assert decision.selected_tier == ModelTier.MID
    assert "Fallback succeeded" in decision.reason

    # Verify cost entry was persisted in traces table scoped to user-1.
    costs = await service.list_costs("user-1", db=db)
    assert costs.total == 1
    assert costs.items[0].provider == "nvidia_nim"
    assert costs.items[0].total_tokens == 300

    # Verify health tracker recorded failure on large and success on mid.
    health = {h.tier: h for h in service.get_providers_health()}
    assert health[ModelTier.LARGE].failure_count == 1
    assert health[ModelTier.LARGE].consecutive_failures == 1
    assert health[ModelTier.MID].success_count == 1
    assert health[ModelTier.MID].latency_ms == pytest.approx(42.5)


@pytest.mark.asyncio
async def test_circuit_breaker_opens_and_routes_around_unhealthy_provider() -> None:
    failing_small = _FakeProvider(
        provider_name="groq",
        tier=ModelTier.SMALL,
        default_model="llama-3.1-8b-instant",
        fail_with=ProviderError("timeout", provider="groq", status_code=408, retryable=True),
    )
    service, _, providers = _make_service(small=failing_small, failure_threshold=2)

    req = LLMRequest(tier=ModelTier.SMALL, messages=[LLMMessage(role="user", content="Hello")])
    # Two calls hit small -> circuit opens after 2 consecutive failures.
    await service.execute_with_fallback(req)
    await service.execute_with_fallback(req)

    assert service.health_tracker.is_circuit_open(ModelTier.SMALL) is True
    health = {h.tier: h for h in service.get_providers_health()}
    assert health[ModelTier.SMALL].circuit_open is True
    assert health[ModelTier.SMALL].healthy is False
    assert health[ModelTier.SMALL].failure_rate == pytest.approx(1.0)

    # Next route decision proactively promotes mid instead of small.
    decision = await service.route_prompt("Hello!")
    assert decision.selected_tier == ModelTier.MID
    assert "circuit breaker" in decision.reason

    # Executing again skips the open-circuit small provider completely.
    prev_small_calls = providers[ModelTier.SMALL].call_count
    resp, _ = await service.execute_with_fallback(req)
    assert resp.tier == ModelTier.MID
    assert providers[ModelTier.SMALL].call_count == prev_small_calls


@pytest.mark.asyncio
async def test_cost_summary_aggregation_baseline_savings_and_user_isolation() -> None:
    service, db, _ = _make_service()

    await service.record_cost(
        "user-a",
        tier=ModelTier.SMALL,
        provider="groq",
        model="llama-3.1-8b-instant",
        prompt_tokens=1000,
        completion_tokens=500,
        latency_ms=18.0,
        db=db,
    )
    await service.record_cost(
        "user-a",
        tier=ModelTier.MID,
        provider="nvidia_nim",
        model="meta/llama-3.1-70b-instruct",
        prompt_tokens=1000,
        completion_tokens=500,
        latency_ms=55.0,
        db=db,
    )
    # Old entry outside 7-day window.
    await service.record_cost(
        "user-a",
        tier=ModelTier.LARGE,
        provider="anthropic",
        model="claude-3-5-sonnet-latest",
        prompt_tokens=1000,
        completion_tokens=1000,
        created_at=utc_now() - timedelta(days=45),
        db=db,
    )
    # Different user's record must never leak into user-a summary.
    await service.record_cost(
        "user-b",
        tier=ModelTier.LARGE,
        provider="anthropic",
        model="claude-3-5-sonnet-latest",
        prompt_tokens=5000,
        completion_tokens=5000,
        db=db,
    )

    summary = await service.get_cost_summary("user-a", days=30, db=db)
    expected_small = calculate_cost(1000, 500, model="llama-3.1-8b-instant", tier=ModelTier.SMALL)
    expected_mid = calculate_cost(1000, 500, model="meta/llama-3.1-70b-instruct", tier=ModelTier.MID)
    expected_total = round(expected_small + expected_mid, 8)
    expected_baseline = round(calculate_baseline_cost(1000, 500) * 2, 8)
    expected_savings = round(expected_baseline - expected_total, 8)
    expected_pct = round((expected_savings / expected_baseline) * 100.0, 2)

    assert summary.total_requests == 2
    assert summary.total_tokens == 3000
    assert summary.total_cost_usd == pytest.approx(expected_total, abs=1e-8)
    assert summary.baseline_large_cost_usd == pytest.approx(expected_baseline, abs=1e-8)
    assert summary.estimated_savings_usd == pytest.approx(expected_savings, abs=1e-8)
    assert summary.savings_usd == pytest.approx(expected_savings, abs=1e-8)
    assert summary.savings_pct == pytest.approx(expected_pct, abs=1e-2)
    assert summary.by_tier == {
        "mid": pytest.approx(expected_mid, abs=1e-8),
        "small": pytest.approx(expected_small, abs=1e-8),
    }
    assert summary.by_provider == {
        "groq": pytest.approx(expected_small, abs=1e-8),
        "nvidia_nim": pytest.approx(expected_mid, abs=1e-8),
    }
    assert summary.requests_by_tier == {"mid": 1, "small": 1}

    # Other user sees only their own record.
    summary_b = await service.get_cost_summary("user-b", days=30, db=db)
    assert summary_b.total_requests == 1
    assert summary_b.total_tokens == 10000
