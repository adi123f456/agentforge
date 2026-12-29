"""Concrete async `httpx` LLM providers for Groq, NVIDIA NIM, and Anthropic.

Each adapter translates AgentForge's normalized `LLMRequest` into the target
vendor's REST API, captures end-to-end latency, extracts normalized token usage,
computes USD cost estimates from per-million-token pricing tables, and raises
structured `ProviderError` instances on missing keys, timeouts, or HTTP errors.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from app.core.config import Settings
from app.core.schemas import LLMRequest, LLMResponse, ModelTier, TokenUsage
from app.llm.base import LLMProvider, ProviderError
from app.observability.redaction import redact_text

# USD per 1M tokens (input_per_1m, output_per_1m). Free-tier quotas apply in practice;
# these rates represent list-price equivalents for cost-savings analytics.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "meta/llama-3.1-70b-instruct": (0.35, 0.40),
    "meta/llama-3.1-8b-instruct": (0.05, 0.08),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
}

_TIER_DEFAULT_PRICING: dict[ModelTier, tuple[float, float]] = {
    ModelTier.SMALL: (0.05, 0.08),
    ModelTier.MID: (0.35, 0.40),
    ModelTier.LARGE: (3.00, 15.00),
}


def get_model_pricing(model: str, tier: ModelTier = ModelTier.SMALL) -> tuple[float, float]:
    """Return `(input_usd_per_1m, output_usd_per_1m)` for a model or tier fallback."""
    return MODEL_PRICING_PER_1M.get(model, _TIER_DEFAULT_PRICING[tier])


def calculate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    tier: ModelTier = ModelTier.SMALL,
) -> float:
    """Compute estimated USD cost rounded to 8 decimal places."""
    in_rate, out_rate = get_model_pricing(model, tier)
    cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return round(cost, 8)


def _is_retryable_status(status_code: int) -> bool:
    return status_code in {408, 429, 500, 502, 503, 504}


def _parse_retry_after(headers: httpx.Headers) -> int | None:
    """Parse numeric `Retry-After` seconds from response headers when present."""
    raw = (headers.get("retry-after") or "").strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        return None
    if seconds <= 0:
        return None
    return max(1, int(round(seconds)))


def _build_http_error(provider_name: str, response: httpx.Response) -> ProviderError:
    """Build a sanitized, actionable `ProviderError` from an HTTP error response."""
    status_code = response.status_code
    retryable = _is_retryable_status(status_code)
    retry_after = _parse_retry_after(response.headers)
    retry_hint = f" Retry after {retry_after}s." if retry_after is not None else ""

    if status_code == 429:
        message = (
            f"{provider_name} rate limit reached (HTTP 429).{retry_hint} "
            "Falling back or try again shortly."
        )
    elif status_code in {502, 503, 504}:
        message = (
            f"{provider_name} is temporarily unavailable or warming up (HTTP {status_code})."
            f"{retry_hint} Try again shortly."
        )
    elif status_code == 408:
        message = (
            f"{provider_name} request timed out (HTTP 408).{retry_hint} Try again shortly."
        )
    elif status_code in {401, 403}:
        message = (
            f"{provider_name} authentication failed (HTTP {status_code}). "
            "Check your API key configuration."
        )
    else:
        message = f"{provider_name} returned HTTP {status_code}."

    return ProviderError(
        message,
        provider=provider_name,
        status_code=status_code,
        retryable=retryable,
        details=redact_text(response.text[:500]),
    )


def _build_timeout_error(
    provider_name: str, timeout_seconds: float, exc: httpx.TimeoutException
) -> ProviderError:
    """Build a retryable `ProviderError` for upstream timeouts (e.g. free-tier cold starts)."""
    return ProviderError(
        f"{provider_name} request timed out after {timeout_seconds:g}s "
        "(possible free-tier cold start or high load). Try again or use a fallback model.",
        provider=provider_name,
        status_code=408,
        retryable=True,
        details=redact_text(str(exc)),
    )


def _build_network_error(provider_name: str, exc: httpx.HTTPError) -> ProviderError:
    """Build a sanitized, retryable `ProviderError` for transport/network failures."""
    safe_err = redact_text(str(exc))
    return ProviderError(
        f"{provider_name} network error: {safe_err}",
        provider=provider_name,
        retryable=True,
        details=safe_err,
    )


class _OpenAICompatibleProvider(LLMProvider):
    """Shared async client logic for OpenAI-compatible chat completions APIs."""

    def __init__(
        self,
        *,
        provider_name: str,
        tier: ModelTier,
        api_key: str,
        base_url: str,
        default_model: str,
        timeout_seconds: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.tier = tier
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self.default_model = default_model
        self._timeout = timeout_seconds
        self._transport = transport

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if not self.is_configured:
            raise ProviderError(
                f"{self.provider_name} API key is not configured.",
                provider=self.provider_name,
                retryable=False,
            )

        model = request.model_override or self.default_model
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": msg.role,
                    "content": msg.content,
                    **({"name": msg.name} if msg.name else {}),
                    **({"tool_call_id": msg.tool_call_id} if msg.tool_call_id else {}),
                }
                for msg in request.messages
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/chat/completions"
        start = time.perf_counter()

        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise _build_timeout_error(self.provider_name, self._timeout, exc) from exc
        except httpx.HTTPError as exc:
            raise _build_network_error(self.provider_name, exc) from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if response.status_code >= 400:
            raise _build_http_error(self.provider_name, response)

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(
                f"{self.provider_name} returned empty choices list.",
                provider=self.provider_name,
                retryable=False,
            )

        first = choices[0]
        content = str((first.get("message") or {}).get("content") or "")
        finish_reason = first.get("finish_reason")
        raw_usage = data.get("usage") or {}
        prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
        completion_tokens = int(raw_usage.get("completion_tokens") or 0)
        total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        resolved_model = str(data.get("model") or model)

        return LLMResponse(
            content=content,
            tier=self.tier,
            provider=self.provider_name,
            model=resolved_model,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
            cost_usd=calculate_cost_usd(resolved_model, prompt_tokens, completion_tokens, self.tier),
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            raw_metadata={"response_id": data.get("id")},
        )


class GroqProvider(_OpenAICompatibleProvider):
    """`small` tier adapter backed by Groq's OpenAI-compatible inference API."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            provider_name="groq",
            tier=ModelTier.SMALL,
            api_key=settings.GROQ_API_KEY,
            base_url=settings.GROQ_BASE_URL,
            default_model=settings.GROQ_MODEL,
            timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
            transport=transport,
        )


class NvidiaNimProvider(_OpenAICompatibleProvider):
    """`mid` tier adapter backed by NVIDIA NIM's OpenAI-compatible endpoint."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            provider_name="nvidia_nim",
            tier=ModelTier.MID,
            api_key=settings.NIM_API_KEY,
            base_url=settings.NIM_BASE_URL,
            default_model=settings.NIM_MODEL,
            timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
            transport=transport,
        )


class AnthropicProvider(LLMProvider):
    """`large` tier adapter backed by Anthropic's Messages REST API."""

    provider_name = "anthropic"
    tier = ModelTier.LARGE
    ANTHROPIC_VERSION = "2023-06-01"

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = settings.ANTHROPIC_API_KEY
        self._base_url = settings.ANTHROPIC_BASE_URL.rstrip("/")
        self.default_model = settings.ANTHROPIC_MODEL
        self._timeout = settings.LLM_TIMEOUT_SECONDS
        self._transport = transport

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if not self.is_configured:
            raise ProviderError(
                "anthropic API key is not configured.",
                provider=self.provider_name,
                retryable=False,
            )

        model = request.model_override or self.default_model
        system_parts: list[str] = []
        messages: list[dict[str, str]] = []
        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                role = "assistant" if msg.role == "assistant" else "user"
                messages.append({"role": role, "content": msg.content})

        if not messages:
            messages.append({"role": "user", "content": ""})

        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": messages,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": self.ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/messages"
        start = time.perf_counter()

        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise _build_timeout_error(self.provider_name, self._timeout, exc) from exc
        except httpx.HTTPError as exc:
            raise _build_network_error(self.provider_name, exc) from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if response.status_code >= 400:
            raise _build_http_error(self.provider_name, response)

        data = response.json()
        blocks = data.get("content") or []
        content = "".join(
            str(block.get("text") or "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        )
        raw_usage = data.get("usage") or {}
        prompt_tokens = int(raw_usage.get("input_tokens") or 0)
        completion_tokens = int(raw_usage.get("output_tokens") or 0)
        total_tokens = prompt_tokens + completion_tokens
        resolved_model = str(data.get("model") or model)

        return LLMResponse(
            content=content,
            tier=self.tier,
            provider=self.provider_name,
            model=resolved_model,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
            cost_usd=calculate_cost_usd(resolved_model, prompt_tokens, completion_tokens, self.tier),
            latency_ms=latency_ms,
            finish_reason=data.get("stop_reason"),
            raw_metadata={"response_id": data.get("id")},
        )
