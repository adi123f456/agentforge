"""Unit tests for `app.llm.structured.generate_structured` and fence stripping."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

from app.core.schemas import LLMMessage, LLMRequest, LLMResponse, ModelTier
from app.llm.base import LLMClient, LLMProvider
from app.llm.structured import StructuredOutputError, generate_structured, strip_code_fences


class SampleReport(BaseModel):
    title: str
    score: int = Field(ge=0, le=100)
    tags: list[str]


class SequencedFakeProvider(LLMProvider):
    """Deterministic fake provider returning queued text outputs and recording prompts."""

    provider_name = "fake"
    tier = ModelTier.SMALL
    default_model = "fake-small"

    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.requests: list[LLMRequest] = []

    @property
    def is_configured(self) -> bool:
        return True

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._outputs:
            raise AssertionError("No fake outputs remaining")
        text = self._outputs.pop(0)
        return LLMResponse(
            content=text,
            tier=self.tier,
            provider=self.provider_name,
            model=self.default_model,
        )


def test_strip_code_fences_variants() -> None:
    fenced = '```json\n{"a": 1}\n```'
    assert strip_code_fences(fenced) == '{"a": 1}'

    prose_wrapped = 'Here is the result:\n```json\n{"a": 2}\n```\nHope that helps.'
    assert strip_code_fences(prose_wrapped) == '{"a": 2}'

    inline_json = 'Answer: {"a": 3} thanks!'
    assert strip_code_fences(inline_json) == '{"a": 3}'


async def test_generate_structured_strips_markdown_fences() -> None:
    fake = SequencedFakeProvider(
        ['```json\n{"title": "Launch", "score": 88, "tags": ["ai", "saas"]}\n```']
    )
    client = LLMClient({ModelTier.SMALL: fake})

    parsed, resp = await generate_structured(
        client,
        response_model=SampleReport,
        messages=[LLMMessage(role="user", content="Generate report")],
    )
    assert parsed.title == "Launch"
    assert parsed.score == 88
    assert parsed.tags == ["ai", "saas"]
    assert resp.provider == "fake"
    assert len(fake.requests) == 1
    assert fake.requests[0].json_mode is True


async def test_generate_structured_retries_with_validation_error_feedback() -> None:
    fake = SequencedFakeProvider(
        [
            '{"title": "Bad", "score": 250, "tags": ["oops"]}',  # out of bounds
            '{"title": "Fixed", "score": 92, "tags": ["ok"]}',
        ]
    )
    client = LLMClient({ModelTier.SMALL: fake})

    parsed, _ = await generate_structured(
        client,
        response_model=SampleReport,
        messages=[LLMMessage(role="user", content="Generate report")],
        max_retries=2,
    )
    assert parsed.title == "Fixed"
    assert parsed.score == 92
    assert len(fake.requests) == 2

    feedback_msg = fake.requests[1].messages[-1].content
    assert "failed JSON/schema validation" in feedback_msg
    assert "less_than_equal" in feedback_msg


async def test_generate_structured_raises_after_max_retries() -> None:
    fake = SequencedFakeProvider(
        [
            "not json at all",
            '{"title": "Still Bad"}',
            '{"title": "Still Bad", "score": -1, "tags": []}',
        ]
    )
    client = LLMClient({ModelTier.SMALL: fake})

    with pytest.raises(StructuredOutputError) as exc_info:
        await generate_structured(
            client,
            response_model=SampleReport,
            messages=[LLMMessage(role="user", content="Generate report")],
            max_retries=2,
        )

    assert exc_info.value.attempts == 3
    assert len(fake.requests) == 3
