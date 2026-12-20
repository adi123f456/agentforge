"""Tests for LLM-as-judge scoring and the Generate -> Critique -> Revise refiner."""

from __future__ import annotations

import json

import pytest

from app.core.schemas import LLMRequest, LLMResponse, ModelTier, TokenUsage
from app.evals.judge import compute_overall_score, evaluate_response
from app.evals.refiner import run_refine_loop
from app.llm.base import LLMClient, LLMProvider, ProviderError


class _FakeProvider(LLMProvider):
    """Configurable test LLM provider supporting offline, scripted, and failing modes."""

    def __init__(
        self,
        *,
        provider_name: str,
        tier: ModelTier,
        configured: bool = True,
        responses: list[str] | None = None,
        fail_with: ProviderError | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.tier = tier
        self.default_model = f"fake-{tier.value}"
        self._configured = configured
        self._responses = list(responses or [])
        self._fail_with = fail_with
        self.calls: list[LLMRequest] = []

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        if self._fail_with is not None:
            raise self._fail_with
        content = self._responses.pop(0) if self._responses else "{}"
        return LLMResponse(
            content=content,
            tier=self.tier,
            provider=self.provider_name,
            model=self.default_model,
            usage=TokenUsage(prompt_tokens=20, completion_tokens=15, total_tokens=35),
            cost_usd=0.0001,
            latency_ms=12.5,
        )


def _make_client(
    *,
    configured: bool = False,
    small_responses: list[str] | None = None,
    mid_responses: list[str] | None = None,
    mid_error: ProviderError | None = None,
) -> LLMClient:
    return LLMClient(
        {
            ModelTier.SMALL: _FakeProvider(
                provider_name="groq",
                tier=ModelTier.SMALL,
                configured=configured,
                responses=small_responses,
            ),
            ModelTier.MID: _FakeProvider(
                provider_name="nvidia_nim",
                tier=ModelTier.MID,
                configured=configured,
                responses=mid_responses,
                fail_with=mid_error,
            ),
            ModelTier.LARGE: _FakeProvider(
                provider_name="anthropic",
                tier=ModelTier.LARGE,
                configured=configured,
            ),
        }
    )


async def test_judge_lexical_fallback_when_unconfigured() -> None:
    """When no API key is configured, judge marks scoring_mode as `lexical_fallback`."""
    client = _make_client(configured=False)
    context = "AgentForge fuses pgvector cosine search and full-text search using Reciprocal Rank Fusion k=60."
    expected = "AgentForge combines pgvector cosine search and full-text search via Reciprocal Rank Fusion with k=60."

    strong = await evaluate_response(
        question="How does AgentForge retrieve chunks?",
        expected_output=expected,
        actual_output=expected,
        context=context,
        tier=ModelTier.MID,
        llm_client=client,
    )
    weak = await evaluate_response(
        question="How does AgentForge retrieve chunks?",
        expected_output=expected,
        actual_output="Bananas grow on tropical trees in warm climates.",
        context=context,
        tier=ModelTier.MID,
        llm_client=client,
    )
    empty = await evaluate_response(
        question="How does AgentForge retrieve chunks?",
        expected_output=expected,
        actual_output="   ",
        context=context,
        tier=ModelTier.MID,
        llm_client=client,
    )

    assert strong.scoring_mode == "lexical_fallback"
    assert strong.rationale.startswith("[lexical_fallback]")
    assert strong.scores.overall > 0.85
    assert strong.completeness > 0.85

    assert weak.scoring_mode == "lexical_fallback"
    assert weak.scores.overall < 0.25
    assert strong.scores.overall > weak.scores.overall

    assert empty.scores.overall == 0.0
    assert empty.completeness == 0.0


async def test_judge_uses_structured_llm_output_when_configured() -> None:
    """With a configured provider, judge parses structured JSON into `EvalScores`."""
    judge_payload = json.dumps(
        {
            "correctness": 0.92,
            "groundedness": 0.88,
            "completeness": 0.9,
            "relevance": 0.95,
            "rationale": "Accurate and strictly grounded in the reference excerpt.",
        }
    )
    client = _make_client(configured=True, mid_responses=[judge_payload])

    result = await evaluate_response(
        question="What dimension are embeddings?",
        expected_output="384 dimensions.",
        actual_output="Embeddings use vector(384).",
        context="public.chunks defines embedding vector(384).",
        tier=ModelTier.MID,
        llm_client=client,
    )

    assert result.scoring_mode == "llm"
    assert "[llm_judge:nvidia_nim/fake-mid]" in result.rationale
    assert result.scores.correctness == 0.92
    assert result.scores.groundedness == 0.88
    assert result.scores.relevance == 0.95
    assert result.completeness == 0.9
    assert result.scores.overall == compute_overall_score(0.92, 0.88, 0.95)
    assert result.usage.total_tokens == 35


async def test_judge_falls_back_on_provider_error() -> None:
    """Transient provider errors gracefully fall back to deterministic scoring."""
    client = _make_client(
        configured=True,
        mid_error=ProviderError("rate limited", provider="nvidia_nim", status_code=429, retryable=True),
    )

    result = await evaluate_response(
        question="What is the pricing?",
        expected_output="Pricing is $3.00 input and $15.00 output.",
        actual_output="Pricing is $3.00 input and $15.00 output.",
        context="claude-3-5-sonnet-latest: (3.00, 15.00).",
        tier=ModelTier.MID,
        llm_client=client,
    )
    assert result.scoring_mode == "lexical_fallback"
    assert "ProviderError" in result.rationale
    assert result.scores.overall > 0.7


async def test_refiner_loop_improves_partial_draft_offline() -> None:
    """Generate -> Critique -> Revise enriches an incomplete draft and computes score_delta."""
    client = _make_client(configured=False)
    context = (
        "AgentForge enables RLS on all domain tables restricting access with auth.uid() = user_id. "
        "InMemoryDatabase mirrors those RLS guarantees by checking _is_owned(table, record, user_id) on every call."
    )
    expected = (
        "Supabase enforces RLS policies using auth.uid() = user_id, and InMemoryDatabase mirrors RLS "
        "via _is_owned(table, record, user_id) on every operation."
    )

    async def partial_draft(_q: str, _ctx: str | None) -> str:
        return "AgentForge enables RLS on tables."

    result = await run_refine_loop(
        question="How is per-user isolation enforced?",
        expected_output=expected,
        context=context,
        generator_tier=ModelTier.SMALL,
        judge_tier=ModelTier.MID,
        llm_client=client,
        answer_generator=partial_draft,
    )

    assert result.initial_draft == "AgentForge enables RLS on tables."
    assert len(result.critique_points) >= 1
    assert len(result.revised_answer) > len(result.initial_draft)
    assert result.revised_scores.overall > result.initial_scores.overall
    assert result.score_delta > 0.0
    assert result.scoring_mode == "lexical_fallback"


async def test_refiner_loop_with_mocked_llm() -> None:
    """Refiner orchestrates draft -> initial eval -> critique -> revise -> revised eval."""
    small_responses = [
        "Chunks use vector search.",
        "Chunks combine pgvector HNSW cosine search and PostgreSQL full-text search via RRF (k=60).",
    ]
    mid_responses = [
        json.dumps(
            {
                "correctness": 0.45,
                "groundedness": 0.8,
                "completeness": 0.4,
                "relevance": 0.6,
                "rationale": "Missing full-text search and RRF details.",
            }
        ),
        json.dumps(
            {
                "critique_points": ["Mention full-text search.", "Specify RRF with k=60."],
                "missing_terms": ["full-text", "RRF", "60"],
            }
        ),
        json.dumps(
            {
                "correctness": 0.96,
                "groundedness": 0.95,
                "completeness": 0.94,
                "relevance": 0.95,
                "rationale": "Complete and grounded answer.",
            }
        ),
    ]
    client = _make_client(configured=True, small_responses=small_responses, mid_responses=mid_responses)

    result = await run_refine_loop(
        question="How are chunks retrieved?",
        expected_output="Hybrid pgvector cosine + full-text search fused with RRF k=60.",
        context="match_chunks_hybrid fuses vector and full-text results with RRF k=60.",
        generator_tier=ModelTier.SMALL,
        judge_tier=ModelTier.MID,
        llm_client=client,
    )

    assert result.scoring_mode == "llm"
    assert result.initial_draft == "Chunks use vector search."
    assert result.critique_points == ["Mention full-text search.", "Specify RRF with k=60."]
    assert "RRF (k=60)" in result.revised_answer
    assert result.score_delta == round(result.revised_scores.overall - result.initial_scores.overall, 4)
    assert result.score_delta > 0.3
    assert result.usage.total_tokens == 35 * 5
