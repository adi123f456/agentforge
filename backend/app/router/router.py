"""FastAPI router exposing AgentForge's semantic routing and cost analytics endpoints.

All routes under `/api/router` require authentication via `Depends(get_current_user)`
and strictly scope cost records and summaries to the authenticated user's `user_id`.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from app.core.auth import get_current_user
from app.core.schemas import (
    CostEntry,
    ModelTier,
    PaginatedResponse,
    RouteDecision,
    UserProfile,
)
from app.router.service import (
    DetailedCostSummary,
    DetailedProviderHealth,
    RouterService,
    get_router_service,
)

router = APIRouter(prefix="/api/router", tags=["router"])


class RouteRequest(BaseModel):
    """Request body for `POST /api/router/route`."""

    prompt: str = Field(min_length=1, max_length=50_000)
    preferred_tier: ModelTier | None = None
    use_llm_tiebreaker: bool = False


@router.post("/route", response_model=RouteDecision)
async def route_prompt(
    payload: RouteRequest,
    user: UserProfile = Depends(get_current_user),
    service: RouterService = Depends(get_router_service),
) -> RouteDecision:
    """Classify a prompt and return the recommended model tier, fallback chain, and cost estimate."""
    _ = user
    return await service.route_prompt(
        payload.prompt,
        preferred_tier=payload.preferred_tier,
        use_llm_tiebreaker=payload.use_llm_tiebreaker,
    )


@router.get("/costs", response_model=PaginatedResponse[CostEntry])
async def get_costs(
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    days: int | None = Query(default=None, ge=1, le=365),
    user: UserProfile = Depends(get_current_user),
    service: RouterService = Depends(get_router_service),
) -> PaginatedResponse[CostEntry]:
    """List paginated per-request token and USD cost records for the authenticated user."""
    return await service.list_costs(user.id, limit=limit, offset=offset, days=days)


@router.get("/costs/summary", response_model=DetailedCostSummary)
async def get_cost_summary(
    days: int = Query(default=30, ge=1, le=365),
    user: UserProfile = Depends(get_current_user),
    service: RouterService = Depends(get_router_service),
) -> DetailedCostSummary:
    """Return aggregated spend, always-largest baseline, savings, and breakdowns."""
    return await service.get_cost_summary(user.id, days=days)


@router.get("/providers/health", response_model=list[DetailedProviderHealth])
async def get_providers_health(
    user: UserProfile = Depends(get_current_user),
    service: RouterService = Depends(get_router_service),
) -> list[DetailedProviderHealth]:
    """Return live availability, latency, failure rate, and circuit-breaker state per provider."""
    _ = user
    return service.get_providers_health()
