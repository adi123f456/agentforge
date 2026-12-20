"""Unit tests for `LLMClient` routing, fallback, and HTTP provider adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from app.core.config import Settings
from app.core.schemas import LLMMessage, LLMRequest, ModelTier
from app.llm.base import LLMClient, ProviderError
from app.llm.providers import (
    AnthropicProvider,
    GroqProvider,
    NvidiaNimProvider,
    calculate_cost_usd,
)


def _mock_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "GROQ_API_KEY": "test-groq-key",
        "NIM_API_KEY": "test-nim-key",
        "ANTHROPIC_API_KEY": "test-anthropic-key",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _openai_handler(expected_host: str, reply_text: str, model_name: str):
    def handler(request: httpx.Request) -> httpx.Response:
        assert expected_host in request.url.host
        assert request.headers["authorization"].startswith("Bearer ")
        body = json.loads(request.content.decode("utf-8"))
        assert body["messages"][0]["content"] == "ping"
        return httpx.Response(
            200,
            json={
                "id": "resp-1",
                "model": model_name,
                "choices": [{"message": {"content": reply_text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
            },
        )

    return httpx.MockTransport(handler)


def _anthropic_handler(reply_text: str):
    def handler(request: httpx.Request) -> httpx.Response:
        assert "anthropic.com" in request.url.host
        assert request.headers["x-api-key"] == "test-anthropic-key"
        body = json.loads(request.content.decode("utf-8"))
        assert body["system"] == "Be concise."
        return httpx.Response(
            200,
            json={
                "id": "msg-1",
                "model": "claude-3-5-sonnet-latest",
                "content": [{"type": "text", "text": reply_text}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 200, "output_tokens": 50},
            },
        )

    return httpx.MockTransport(handler)


async def test_llm_client_routes_all_three_tiers() -> None:
    cfg = _mock_settings()
    client = LLMClient(
        {
            ModelTier.SMALL: GroqProvider(cfg, transport=_openai_handler("groq.com", "groq-ok", cfg.GROQ_MODEL)),
            ModelTier.MID: NvidiaNimProvider(cfg, transport=_openai_handler("nvidia.com", "nim-ok", cfg.NIM_MODEL)),
            ModelTier.LARGE: AnthropicProvider(cfg, transport=_anthropic_handler("claude-ok")),
        }
    )

    r_small = await client.chat("ping", tier=ModelTier.SMALL)
    assert r_small.provider == "groq"
    assert r_small.content == "groq-ok"
    assert r_small.usage.total_tokens == 160
    assert r_small.cost_usd == calculate_cost_usd(cfg.GROQ_MODEL, 120, 40, ModelTier.SMALL)

    r_mid = await client.chat("ping", tier=ModelTier.MID)
    assert r_mid.provider == "nvidia_nim"
    assert r_mid.content == "nim-ok"
    assert r_mid.cost_usd > 0

    r_large = await client.chat("ping", system="Be concise.", tier=ModelTier.LARGE)
    assert r_large.provider == "anthropic"
    assert r_large.content == "claude-ok"
    assert r_large.usage.total_tokens == 250
    assert r_large.cost_usd == calculate_cost_usd("claude-3-5-sonnet-latest", 200, 50, ModelTier.LARGE)


async def test_unconfigured_provider_raises_provider_error() -> None:
    cfg = _mock_settings(GROQ_API_KEY="")
    provider = GroqProvider(cfg)
    assert provider.is_configured is False

    with pytest.raises(ProviderError) as exc_info:
        await provider.generate(
            LLMRequest(tier=ModelTier.SMALL, messages=[LLMMessage(role="user", content="hi")])
        )
    assert exc_info.value.provider == "groq"
    assert exc_info.value.retryable is False


async def test_fallback_on_retryable_http_429() -> None:
    def rate_limit(_: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limit"})

    cfg = _mock_settings()
    client = LLMClient(
        {
            ModelTier.SMALL: GroqProvider(cfg, transport=httpx.MockTransport(rate_limit)),
            ModelTier.MID: NvidiaNimProvider(cfg, transport=_openai_handler("nvidia.com", "fallback-ok", cfg.NIM_MODEL)),
        }
    )

    resp = await client.generate_with_fallback(
        LLMRequest(tier=ModelTier.SMALL, messages=[LLMMessage(role="user", content="ping")]),
        fallback_tiers=[ModelTier.MID],
    )
    assert resp.tier == ModelTier.MID
    assert resp.content == "fallback-ok"


async def test_provider_timeout_marks_retryable() -> None:
    def timeout_handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    cfg = _mock_settings()
    provider = GroqProvider(cfg, transport=httpx.MockTransport(timeout_handler))

    with pytest.raises(ProviderError) as exc_info:
        await provider.generate(
            LLMRequest(tier=ModelTier.SMALL, messages=[LLMMessage(role="user", content="ping")])
        )
    assert exc_info.value.status_code == 408
    assert exc_info.value.retryable is True
