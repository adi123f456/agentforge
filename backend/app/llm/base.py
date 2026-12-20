"""Abstract LLM provider contract and tiered `LLMClient` facade.

Stage 1 domains should depend on `LLMClient` (or `get_llm_client()`) rather
than calling vendor SDKs or HTTP APIs directly. This guarantees consistent
provider routing, normalized token/cost accounting, and clean test injection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

from app.core.config import Settings, get_settings
from app.core.schemas import LLMMessage, LLMRequest, LLMResponse, ModelTier


class ProviderError(RuntimeError):
    """Structured exception raised when an upstream LLM provider call fails."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        retryable: bool = False,
        details: str | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.details = details or ""


class LLMProvider(ABC):
    """Abstract async interface implemented by every model provider adapter."""

    provider_name: str
    tier: ModelTier
    default_model: str

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required credentials are present in configuration."""

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a completion request and return a normalized `LLMResponse`."""


class LLMClient:
    """Unified facade routing `LLMRequest` calls across small, mid, and large tiers."""

    def __init__(self, providers: Mapping[ModelTier, LLMProvider]) -> None:
        self._providers: dict[ModelTier, LLMProvider] = dict(providers)

    def get_provider(self, tier: ModelTier) -> LLMProvider:
        """Return the registered provider adapter for the requested tier."""
        provider = self._providers.get(tier)
        if provider is None:
            raise ProviderError(
                f"No provider registered for tier {tier.value!r}.",
                provider="unregistered",
                retryable=False,
            )
        return provider

    def configured_status(self) -> dict[str, bool]:
        """Map provider name to credential readiness flag."""
        return {p.provider_name: p.is_configured for p in self._providers.values()}

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Dispatch an `LLMRequest` to the provider registered for `request.tier`."""
        provider = self.get_provider(request.tier)
        return await provider.generate(request)

    async def generate_with_fallback(
        self,
        request: LLMRequest,
        fallback_tiers: list[ModelTier] | None = None,
    ) -> LLMResponse:
        """Attempt `request.tier`, falling back through `fallback_tiers` on retryable errors."""
        chain = [request.tier] + [t for t in (fallback_tiers or []) if t != request.tier]
        last_error: ProviderError | None = None
        for tier in chain:
            provider = self._providers.get(tier)
            if provider is None or not provider.is_configured:
                continue
            try:
                tier_request = request.model_copy(update={"tier": tier})
                return await provider.generate(tier_request)
            except ProviderError as exc:
                last_error = exc
                if not exc.retryable:
                    raise
        if last_error is not None:
            raise last_error
        raise ProviderError(
            f"No configured provider available for fallback chain {[t.value for t in chain]}.",
            provider="router",
            retryable=False,
        )

    async def chat(
        self,
        prompt: str,
        *,
        tier: ModelTier = ModelTier.SMALL,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Convenience wrapper for single-turn system + user text prompts."""
        messages: list[LLMMessage] = []
        if system:
            messages.append(LLMMessage(role="system", content=system))
        messages.append(LLMMessage(role="user", content=prompt))
        return await self.generate(
            LLMRequest(
                tier=tier,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        )


def build_default_llm_client(settings: Settings | None = None) -> LLMClient:
    """Construct the default `LLMClient` wired to Groq, NVIDIA NIM, and Anthropic."""
    from app.llm.providers import AnthropicProvider, GroqProvider, NvidiaNimProvider

    cfg = settings or get_settings()
    return LLMClient(
        {
            ModelTier.SMALL: GroqProvider(cfg),
            ModelTier.MID: NvidiaNimProvider(cfg),
            ModelTier.LARGE: AnthropicProvider(cfg),
        }
    )


_llm_client_instance: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """Return the cached default `LLMClient` singleton."""
    global _llm_client_instance
    if _llm_client_instance is None:
        _llm_client_instance = build_default_llm_client()
    return _llm_client_instance
