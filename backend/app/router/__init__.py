"""AgentForge semantic/cost router and provider health package.

Exports the FastAPI `router` for Stage 2 mounting alongside pricing utilities,
the prompt difficulty classifier, and `RouterService`.
"""

from app.router.classifier import (
    ClassificationResult,
    classify_prompt,
    classify_prompt_deterministic,
)
from app.router.pricing import (
    MODEL_PRICING_PER_1K,
    ModelPricing,
    calculate_baseline_cost,
    calculate_cost,
    calculate_savings,
    estimate_request_cost,
    estimate_tokens,
    get_pricing,
)
from app.router.router import RouteRequest, router
from app.router.service import (
    FALLBACK_CHAINS,
    DetailedCostSummary,
    DetailedProviderHealth,
    ProviderHealthTracker,
    RouterService,
    get_router_service,
    reset_router_service,
)

__all__ = [
    "ClassificationResult",
    "DetailedCostSummary",
    "DetailedProviderHealth",
    "FALLBACK_CHAINS",
    "MODEL_PRICING_PER_1K",
    "ModelPricing",
    "ProviderHealthTracker",
    "RouteRequest",
    "RouterService",
    "calculate_baseline_cost",
    "calculate_cost",
    "calculate_savings",
    "classify_prompt",
    "classify_prompt_deterministic",
    "estimate_request_cost",
    "estimate_tokens",
    "get_pricing",
    "get_router_service",
    "reset_router_service",
    "router",
]
