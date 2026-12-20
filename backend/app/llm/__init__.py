"""Unified multi-provider LLM abstraction package.

Provides a single async `LLMClient` facade across `small` (Groq), `mid`
(NVIDIA NIM), and `large` (Anthropic Claude) tiers, concrete `httpx`-backed
provider implementations, and Pydantic v2 structured JSON output generation
with automatic validation-error retries.
"""

from app.llm.base import LLMClient, LLMProvider, ProviderError, get_llm_client
from app.llm.providers import (
    AnthropicProvider,
    GroqProvider,
    NvidiaNimProvider,
    calculate_cost_usd,
    get_model_pricing,
)
from app.llm.structured import StructuredOutputError, generate_structured

__all__ = [
    "AnthropicProvider",
    "GroqProvider",
    "LLMClient",
    "LLMProvider",
    "NvidiaNimProvider",
    "ProviderError",
    "StructuredOutputError",
    "calculate_cost_usd",
    "generate_structured",
    "get_llm_client",
    "get_model_pricing",
]
