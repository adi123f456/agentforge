"""API endpoint tests for `/api/evals/*` and `/api/debate/*` routes."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.auth import get_current_user
from app.core.database import InMemoryDatabase, get_db
from app.core.schemas import ModelTier, UserProfile
from app.evals import router as evals_debate_router
from app.llm.base import LLMClient, LLMProvider, get_llm_client


class _OfflineProvider(LLMProvider):
    def __init__(self, name: str, tier: ModelTier) -> None:
        self.provider_name = name
        self.tier = tier
        self.default_model = f"offline-{tier.value}"

    @property
    def is_configured(self) -> bool:
        return False

    async def generate(self, request):  # pragma: no cover - never invoked while unconfigured
        raise AssertionError("Offline provider should not be called.")


def _build_test_app(*, override_auth: bool = True) -> tuple[FastAPI, InMemoryDatabase]:
    app = FastAPI()
    app.include_router(evals_debate_router)
    db = InMemoryDatabase()
    offline_llm = LLMClient(
        {
            ModelTier.SMALL: _OfflineProvider("groq", ModelTier.SMALL),
            ModelTier.MID: _OfflineProvider("nvidia_nim", ModelTier.MID),
            ModelTier.LARGE: _OfflineProvider("anthropic", ModelTier.LARGE),
        }
    )
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_llm_client] = lambda: offline_llm
    if override_auth:
        app.dependency_overrides[get_current_user] = lambda: UserProfile(
            id="test-user-1",
            email="tester@agentforge.local",
            display_name="Tester",
        )
    return app, db


def test_endpoints_require_auth() -> None:
    """All `/api/evals` and `/api/debate` endpoints fail closed with 401 without auth."""
    app, _ = _build_test_app(override_auth=False)
    client = TestClient(app)

    assert client.get("/api/evals/datasets").status_code == 401
    assert client.post("/api/evals/run", json={"dataset_name": "agentforge_core"}).status_code == 401
    assert client.get("/api/evals/runs").status_code == 401
    assert client.get("/api/evals/runs/missing").status_code == 401
    assert client.get("/api/evals/trends").status_code == 401
    assert client.post("/api/debate/run", json={"topic": "Test topic"}).status_code == 401


def test_evals_full_api_lifecycle() -> None:
    """Exercises datasets, run, runs list, run detail, trends, and 404 handling."""
    app, _ = _build_test_app()
    client = TestClient(app)

    # GET /datasets
    ds_resp = client.get("/api/evals/datasets")
    assert ds_resp.status_code == 200
    datasets = ds_resp.json()
    assert len(datasets) >= 2
    assert any(d["name"] == "agentforge_core" for d in datasets)

    # POST /run with unknown dataset -> 404
    missing_ds = client.post("/api/evals/run", json={"dataset_name": "nonexistent_suite"})
    assert missing_ds.status_code == 404

    # POST /run (standard)
    run1_resp = client.post(
        "/api/evals/run",
        json={
            "dataset_name": "agentforge_core",
            "model_tier": "small",
            "pass_threshold": 0.6,
            "use_refiner": False,
        },
    )
    assert run1_resp.status_code == 200
    run1 = run1_resp.json()
    assert run1["dataset_name"] == "agentforge_core"
    assert run1["case_count"] == 6
    assert run1["summary"]["regression_detected"] is False
    assert run1["summary"]["refiner_enabled"] is False

    # POST /run with critique-revise via query alias
    run2_resp = client.post(
        "/api/evals/run?refine=true",
        json={
            "dataset_name": "agentforge_core",
            "model_tier": "small",
            "pass_threshold": 0.6,
        },
    )
    assert run2_resp.status_code == 200
    run2 = run2_resp.json()
    assert run2["summary"]["refiner_enabled"] is True

    # GET /runs
    list_resp = client.get("/api/evals/runs", params={"dataset_name": "agentforge_core", "limit": 10})
    assert list_resp.status_code == 200
    listing = list_resp.json()
    assert listing["total"] == 2
    assert len(listing["items"]) == 2

    # GET /runs/{run_id}
    detail_resp = client.get(f"/api/evals/runs/{run1['id']}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["id"] == run1["id"]

    # GET /runs/unknown -> 404
    assert client.get("/api/evals/runs/unknown-id").status_code == 404

    # GET /trends
    trends_resp = client.get("/api/evals/trends", params={"dataset_name": "agentforge_core"})
    assert trends_resp.status_code == 200
    trends = trends_resp.json()
    assert len(trends) == 2
    assert trends[0]["run_id"] == run1["id"]
    assert trends[1]["run_id"] == run2["id"]


def test_debate_run_endpoint_and_validation() -> None:
    """Tests `/api/debate/run` happy path and round-bound validation (1..5)."""
    app, _ = _build_test_app()
    client = TestClient(app)

    ok_resp = client.post(
        "/api/debate/run",
        json={
            "topic": "Should internal RAG systems always enforce strict abstention?",
            "rounds": 2,
            "debater_tier": "small",
            "judge_tier": "mid",
        },
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert len(body["rounds"]) == 2
    assert body["verdict"]["winner"] in {"proponent", "opponent", "draw"}
    assert 0.0 <= body["verdict"]["confidence"] <= 1.0

    bad_rounds = client.post(
        "/api/debate/run",
        json={"topic": "Invalid round count", "rounds": 6},
    )
    assert bad_rounds.status_code == 422
