"""Tests for deterministic and LLM tie-breaker prompt difficulty classification."""

from __future__ import annotations

import pytest

from app.core.schemas import DifficultyLevel, LLMRequest, LLMResponse, ModelTier, TokenUsage
from app.llm.base import LLMClient, LLMProvider, ProviderError
from app.router.classifier import classify_prompt, classify_prompt_deterministic


class _StubProvider(LLMProvider):
    def __init__(
        self,
        *,
        provider_name: str,
        tier: ModelTier,
        default_model: str,
        content: str = "",
        error: ProviderError | None = None,
        configured: bool = True,
    ) -> None:
        self.provider_name = provider_name
        self.tier = tier
        self.default_model = default_model
        self._content = content
        self._error = error
        self._configured = configured
        self.calls = 0

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return LLMResponse(
            content=self._content,
            tier=self.tier,
            provider=self.provider_name,
            model=self.default_model,
            usage=TokenUsage(prompt_tokens=20, completion_tokens=20, total_tokens=40),
            cost_usd=0.00001,
            latency_ms=12.0,
        )


@pytest.mark.parametrize(
    "prompt",
    [
        "Hi there!",
        "What is the capital of France?",
        "Define idempotency in one sentence.",
        "Translate 'good morning' to Spanish.",
    ],
)
def test_easy_prompts_classified_simple(prompt: str) -> None:
    result = classify_prompt_deterministic(prompt)
    assert result.difficulty == DifficultyLevel.SIMPLE
    assert result.label == "easy"
    assert 0.5 <= result.confidence <= 1.0
    assert "easy" in result.rationale
    assert result.used_llm_tiebreaker is False


@pytest.mark.parametrize(
    "prompt",
    [
        "Compare REST APIs and GraphQL for a mobile app, listing pros and cons for caching, versioning, and payload size.",
        "Write a Python function to parse CSV rows and summarize numeric columns:\n```python\ndef summarize(path):\n    pass\n```",
        "Analyze this workflow and suggest two unit test cases to verify the API query returns paginated results cleanly.",
    ],
)
def test_medium_prompts_classified_moderate(prompt: str) -> None:
    result = classify_prompt_deterministic(prompt)
    assert result.difficulty == DifficultyLevel.MODERATE
    assert result.label == "medium"
    assert result.score >= 0.30


@pytest.mark.parametrize(
    "prompt",
    [
        (
            "Design a distributed microservice architecture with Raft consensus, "
            "deadlock prevention, concurrency guarantees, and a full threat model. "
            "Compare trade-offs step-by-step and return strict JSON schema output."
        ),
        (
            "Perform a root cause analysis and security audit on this migration strategy. "
            "1. Evaluate failure modes across shards.\n"
            "2. Optimize time complexity using dynamic programming.\n"
            "3. Derive the formal proof for consistency.\n"
            "4. Use tool calls to query the database and validate the SQL JOINs.\n"
            "```sql\nSELECT a.id FROM orders a JOIN payments b ON a.id = b.order_id;\n```"
        ),
    ],
)
def test_hard_prompts_classified_complex(prompt: str) -> None:
    result = classify_prompt_deterministic(prompt)
    assert result.difficulty == DifficultyLevel.COMPLEX
    assert result.label == "hard"
    assert result.score >= 0.62
    assert len(result.signals) >= 2


@pytest.mark.asyncio
async def test_llm_tiebreaker_resolves_borderline_prompt() -> None:
    # Prompt sits near the simple/moderate boundary.
    borderline = "Explain how to write a Python API query with basic error handling and logging for our service."
    det = classify_prompt_deterministic(borderline)
    assert 0.24 <= det.score <= 0.37 or 0.55 <= det.score <= 0.69

    stub = _StubProvider(
        provider_name="groq",
        tier=ModelTier.SMALL,
        default_model="llama-3.1-8b-instant",
        content='{"difficulty": "hard", "confidence": 0.88, "rationale": "Requires API design judgement."}',
    )
    client = LLMClient({ModelTier.SMALL: stub})
    result = await classify_prompt(borderline, llm_client=client, use_llm_tiebreaker=True)
    assert stub.calls == 1
    assert result.used_llm_tiebreaker is True
    assert result.difficulty == DifficultyLevel.COMPLEX
    assert result.label == "hard"
    assert result.confidence == pytest.approx(0.88)


@pytest.mark.asyncio
async def test_llm_tiebreaker_falls_back_gracefully_on_error() -> None:
    borderline = "Explain how to write a Python API query with basic error handling and logging for our service."
    det = classify_prompt_deterministic(borderline)
    stub = _StubProvider(
        provider_name="groq",
        tier=ModelTier.SMALL,
        default_model="llama-3.1-8b-instant",
        error=ProviderError("rate limited", provider="groq", status_code=429, retryable=True),
    )
    client = LLMClient({ModelTier.SMALL: stub})
    result = await classify_prompt(borderline, llm_client=client, use_llm_tiebreaker=True)
    assert stub.calls == 1
    assert result.used_llm_tiebreaker is False
    assert result.difficulty == det.difficulty


@pytest.mark.asyncio
async def test_llm_tiebreaker_skipped_for_unambiguous_prompt() -> None:
    stub = _StubProvider(
        provider_name="groq",
        tier=ModelTier.SMALL,
        default_model="llama-3.1-8b-instant",
        content='{"difficulty": "hard", "confidence": 0.9, "rationale": "unused"}',
    )
    client = LLMClient({ModelTier.SMALL: stub})
    result = await classify_prompt("Hi!", llm_client=client, use_llm_tiebreaker=True)
    assert stub.calls == 0
    assert result.difficulty == DifficultyLevel.SIMPLE
