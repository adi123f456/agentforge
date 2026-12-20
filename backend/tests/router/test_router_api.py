"""FastAPI endpoint tests for `/api/router` routes, auth scoping, and pagination."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.auth import get_current_user
from app.core.database import InMemoryDatabase
from app.core.schemas import LLMRequest, LLMResponse, ModelTier, TokenUsage, UserProfile
from app.llm.base import LLMClient, LLMProvider
from app.router import router as router_api
from app.router.service import ProviderHealthTracker, RouterService, get_router_service


class _MinimalProvider(LLMProvider):
    def __init__(self, provider_name: str, tier: ModelTier, model: str, configured: bool = True) -> None:
        self.provider_name = provider_name
        self.tier = tier
        self.default_model = model
        self._configured = configured

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            content="ok",
            tier=self.tier,
            provider=self.provider_name,
            model=self.default_model,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
        )


def _build_test_app() -> tuple[FastAPI, RouterService, InMemoryDatabase, dict[str, UserProfile]]:
    app = FastAPI()
    app.include_router(router_api)

    db = InMemoryDatabase()
    client = LLMClient(
        {
            ModelTier.SMALL: _MinimalProvider("groq", ModelTier.SMALL, "llama-3.1-8b-instant", configured=True),
            ModelTier.MID: _MinimalProvider("nvidia_nim", ModelTier.MID, "meta/llama-3.1-70b-instruct", configured=True),
            ModelTier.LARGE: _MinimalProvider("anthropic", ModelTier.LARGE, "claude-3-5-sonnet-latest", configured=False),
        }
    )
    service = RouterService(
        llm_client=client,
        db=db,
        health_tracker=ProviderHealthTracker(failure_threshold=3),
    )
    active_user = {"current": UserProfile(id="user-1", email="u1@example.com")}

    async def _override_user() -> UserProfile:
        return active_user["current"]

    app.dependency_overrides[get_current_user] = _override_user
    app.dependency_overrides[get_router_service] = lambda: service
    return app, service, db, active_user


def test_router_endpoints_require_auth() -> None:
    app = FastAPI()
    app.include_router(router_api)
    client = TestClient(app)

    assert client.post("/api/router/route", json={"prompt": "Hello"}).status_code == 401
    assert client.get("/api/router/costs").status_code == 401
    assert client.get("/api/router/costs/summary").status_code == 401
    assert client.get("/api/router/providers/health").status_code == 401


def test_route_endpoint_auto_and_override() -> None:
    app, _, _, _ = _build_test_app()
    client = TestClient(app)

    res_easy = client.post("/api/router/route", json={"prompt": "Hi!"})
    assert res_easy.status_code == 200
    body = res_easy.json()
    assert body["difficulty"] == "simple"
    assert body["selected_tier"] == "small"
    assert body["provider"] == "groq"
    assert body["fallback_chain"] == ["mid", "large"]

    res_override = client.post(
        "/api/router/route",
        json={"prompt": "Hi!", "preferred_tier": "large"},
    )
    assert res_override.status_code == 200
    override_body = res_override.json()
    assert override_body["selected_tier"] == "large"
    assert override_body["provider"] == "anthropic"
    assert override_body["confidence"] == 1.0


@pytest.mark.asyncio
async def test_costs_pagination_summary_and_isolation() -> None:
    app, service, db, active_user = _build_test_app()
    client = TestClient(app)

    for i in range(5):
        await service.record_cost(
            "user-1",
            tier=ModelTier.SMALL if i < 3 else ModelTier.MID,
            prompt_tokens=500,
            completion_tokens=250,
            latency_ms=20.0 + i,
            db=db,
        )
    await service.record_cost(
        "user-2",
        tier=ModelTier.LARGE,
        prompt_tokens=1000,
        completion_tokens=1000,
        latency_ms=100.0,
        db=db,
    )

    page1 = client.get("/api/router/costs?limit=2&offset=0")
    assert page1.status_code == 200
    p1_data = page1.json()
    assert p1_data["total"] == 5
    assert len(p1_data["items"]) == 2
    assert p1_data["limit"] == 2
    assert p1_data["offset"] == 0

    page3 = client.get("/api/router/costs?limit=2&offset=4")
    assert page3.status_code == 200
    assert len(page3.json()["items"]) == 1

    summary_res = client.get("/api/router/costs/summary?days=30")
    assert summary_res.status_code == 200
    summary = summary_res.json()
    assert summary["total_requests"] == 5
    assert summary["total_tokens"] == 3750
    assert summary["estimated_savings_usd"] > 0
    assert summary["savings_usd"] == summary["estimated_savings_usd"]
    assert summary["savings_pct"] > 80.0
    assert summary["requests_by_tier"] == {"mid": 2, "small": 3}

    # Switch user and confirm complete isolation.
    active_user["current"] = UserProfile(id="user-2", email="u2@example.com")
    u2_costs = client.get("/api/router/costs")
    assert u2_costs.status_code == 200
    assert u2_costs.json()["total"] == 1
    assert u2_costs.json()["items"][0]["tier"] == "large"


def test_providers_health_endpoint() -> None:
    app, service, _, _ = _build_test_app()
    service.health_tracker.record_success(ModelTier.SMALL, 15.0)
    service.health_tracker.record_failure(ModelTier.MID, "502 bad gateway", latency_ms=80.0)

    client = TestClient(app)
    res = client.get("/api/router/providers/health")
    assert res.status_code == 200
    rows = {row["tier"]: row for row in res.json()}
    assert set(rows.keys()) == {"small", "mid", "large"}
    assert rows["small"]["configured"] is True
    assert rows["small"]["healthy"] is True
    assert rows["small"]["latency_ms"] == pytest.approx(15.0)
    assert rows["mid"]["failure_count"] == 1
    assert rows["mid"]["failure_rate"] == pytest.approx(1.0)
    assert rows["large"]["configured"] is False
    assert rows["large"]["healthy"] is False
