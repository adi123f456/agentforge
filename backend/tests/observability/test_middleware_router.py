"""Tests for observability middleware, rate limiting, error handlers, and API routes."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi import FastAPI, HTTPException, Query
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from app.core.auth import get_current_user
from app.core.config import get_settings
from app.core.database import InMemoryDatabase, reset_db
from app.core.schemas import ApiError, ModelTier, TraceRecord, UserProfile
from app.observability import (
    JsonFormatter,
    LangfuseClient,
    install_observability,
    reset_langfuse_client,
    router,
)


def _build_test_app(
    *,
    rate_limit_requests: int = 120,
    rate_limit_window_seconds: float = 60.0,
    enable_rate_limit: bool = True,
    user: UserProfile | None = None,
) -> FastAPI:
    app = FastAPI()
    install_observability(
        app,
        rate_limit_requests=rate_limit_requests,
        rate_limit_window_seconds=rate_limit_window_seconds,
        enable_rate_limit=enable_rate_limit,
    )
    app.include_router(router)

    if user is not None:
        app.dependency_overrides[get_current_user] = lambda: user

    @app.get("/test/ok")
    async def ok_route() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/test/http-error")
    async def http_err() -> None:
        raise HTTPException(status_code=403, detail="Forbidden resource")

    @app.get("/test/http-dict-error")
    async def http_dict_err() -> None:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "bad_input",
                "message": "Invalid token Bearer secret_token_123456789",
                "details": {"api_key": "sk-12345678901234567890"},
            },
        )

    @app.get("/test/crash")
    async def crash() -> None:
        raise RuntimeError("secret database password=ultra-secret-pw")

    class SamplePayload(BaseModel):
        count: int = Field(ge=1)

    @app.post("/test/validate")
    async def validate(body: SamplePayload) -> dict[str, int]:
        return {"count": body.count}

    @app.get("/test/param")
    async def param_check(n: int = Query(ge=1)) -> dict[str, int]:
        return {"n": n}

    return app


@pytest.fixture()
def memory_db() -> InMemoryDatabase:
    db = InMemoryDatabase()
    reset_db(db)
    reset_langfuse_client(LangfuseClient())
    yield db
    reset_db(None)
    reset_langfuse_client(None)


def test_request_id_middleware_propagates_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    app = _build_test_app()
    client = TestClient(app)

    http_logger = logging.getLogger("agentforge.observability.http")
    caplog.set_level(logging.INFO, logger="agentforge.observability.http")

    resp = client.get("/test/ok", headers={"X-Request-ID": "custom-req-42"})
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "custom-req-42"

    # Malicious/invalid request ID falls back to generated UUID
    resp_invalid = client.get("/test/ok", headers={"X-Request-ID": "bad\nheader"})
    assert resp_invalid.status_code == 200
    assert resp_invalid.headers["X-Request-ID"] != "bad\nheader"
    assert len(resp_invalid.headers["X-Request-ID"]) >= 16

    formatter = JsonFormatter()
    records = [r for r in caplog.records if r.name == http_logger.name]
    assert len(records) >= 2
    parsed = json.loads(formatter.format(records[0]))
    assert parsed["request_id"] == "custom-req-42"
    assert parsed["status_code"] == 200
    assert parsed["path"] == "/test/ok"
    assert parsed["latency_ms"] >= 0.0


def test_rate_limiter_returns_429_with_api_error_and_retry_after() -> None:
    app = _build_test_app(rate_limit_requests=2, rate_limit_window_seconds=30.0)
    client = TestClient(app)

    assert client.get("/test/ok").status_code == 200
    r2 = client.get("/test/ok")
    assert r2.status_code == 200
    assert r2.headers["X-RateLimit-Limit"] == "2"
    assert r2.headers["X-RateLimit-Remaining"] == "0"

    r3 = client.get("/test/ok")
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1
    assert "X-Request-ID" in r3.headers
    err = ApiError.model_validate(r3.json())
    assert err.code == "rate_limit_exceeded"
    assert err.details["limit"] == 2

    # Exempt health endpoint stays accessible even when bucket is exhausted
    assert client.get("/api/observability/health").status_code == 200

    # Separate authenticated bearer fingerprint gets an independent bucket
    r_other = client.get("/test/ok", headers={"Authorization": "Bearer different_user_token_xyz"})
    assert r_other.status_code == 200


def test_global_error_handlers_return_uniform_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    get_settings.cache_clear()
    try:
        app = _build_test_app()
        client = TestClient(app, raise_server_exceptions=False)

        r_http = client.get("/test/http-error")
        assert r_http.status_code == 403
        err_http = ApiError.model_validate(r_http.json())
        assert err_http.code == "http_403"
        assert err_http.message == "Forbidden resource"

        r_dict = client.get("/test/http-dict-error")
        assert r_dict.status_code == 400
        err_dict = ApiError.model_validate(r_dict.json())
        assert err_dict.code == "bad_input"
        assert "secret_token_123456789" not in err_dict.message
        assert err_dict.details["api_key"] == "[REDACTED]"

        r_404 = client.get("/does-not-exist")
        assert r_404.status_code == 404
        assert ApiError.model_validate(r_404.json()).code == "http_404"

        r_422 = client.post("/test/validate", json={"count": 0})
        assert r_422.status_code == 422
        err_422 = ApiError.model_validate(r_422.json())
        assert err_422.code == "validation_error"
        assert len(err_422.details["errors"]) == 1

        r_500 = client.get("/test/crash")
        assert r_500.status_code == 500
        err_500 = ApiError.model_validate(r_500.json())
        assert err_500.code == "internal_server_error"
        assert "ultra-secret-pw" not in r_500.text
        assert "Traceback" not in r_500.text
        assert "error_type" not in err_500.details
    finally:
        get_settings.cache_clear()


def test_traces_crud_filtering_isolation_and_summary(memory_db: InMemoryDatabase) -> None:
    user_a = UserProfile(id="user-a", email="a@example.com")
    user_b = UserProfile(id="user-b", email="b@example.com")

    app = _build_test_app(user=user_a)
    client = TestClient(app)

    # POST overrides spoofed user_id and redacts secrets
    payload_1 = TraceRecord(
        user_id="spoofed-user",
        name="rag.answer",
        session_id="sess-1",
        input_summary="What is Q3 EBITDA? Bearer super_secret_bearer_token",
        output_summary="Q3 EBITDA is $4.2M",
        status="ok",
        model_tier=ModelTier.SMALL,
        provider="groq",
        model="llama-3.1-8b-instant",
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        cost_usd=0.0002,
        latency_ms=100.0,
        metadata={"api_key": "gsk_1234567890abcdef"},
    )
    resp1 = client.post("/api/observability/traces", json=payload_1.model_dump(mode="json"))
    assert resp1.status_code == 201
    saved1 = TraceRecord.model_validate(resp1.json())
    assert saved1.user_id == "user-a"
    assert "super_secret_bearer_token" not in saved1.input_summary
    assert saved1.metadata["api_key"] == "[REDACTED]"

    payload_2 = TraceRecord(
        user_id="user-a",
        name="agent.research",
        session_id="sess-1",
        input_summary="Deep research",
        status="error",
        model_tier=ModelTier.LARGE,
        provider="anthropic",
        model="claude-3-5-sonnet-latest",
        prompt_tokens=400,
        completion_tokens=100,
        total_tokens=500,
        cost_usd=0.015,
        latency_ms=1000.0,
    )
    assert client.post("/api/observability/traces", json=payload_2.model_dump(mode="json")).status_code == 201

    payload_3 = TraceRecord(
        user_id="user-a",
        name="router.classify",
        session_id="sess-2",
        input_summary="Simple ping",
        status="ok",
        model_tier=ModelTier.SMALL,
        provider="groq",
        model="llama-3.1-8b-instant",
        total_tokens=50,
        cost_usd=0.0001,
        latency_ms=200.0,
    )
    assert client.post("/api/observability/traces", json=payload_3.model_dump(mode="json")).status_code == 201

    # Filter by status, model_tier, session_id, search
    all_resp = client.get("/api/observability/traces")
    assert all_resp.status_code == 200
    assert all_resp.json()["total"] == 3

    err_resp = client.get("/api/observability/traces?status=error")
    assert err_resp.json()["total"] == 1
    assert err_resp.json()["items"][0]["name"] == "agent.research"

    tier_resp = client.get("/api/observability/traces?model_tier=small")
    assert tier_resp.json()["total"] == 2

    sess_resp = client.get("/api/observability/traces?session_id=sess-1")
    assert sess_resp.json()["total"] == 2

    search_resp = client.get("/api/observability/traces?search=ebitda")
    assert search_resp.json()["total"] == 1

    # Single trace lookup
    detail_resp = client.get(f"/api/observability/traces/{saved1.id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["id"] == saved1.id

    missing_resp = client.get("/api/observability/traces/nonexistent")
    assert missing_resp.status_code == 404
    assert ApiError.model_validate(missing_resp.json()).code == "trace_not_found"

    # Summary KPIs across all user-a traces
    summary_resp = client.get("/api/observability/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["total_traces"] == 3
    assert summary["error_count"] == 1
    assert summary["error_rate"] == pytest.approx(0.3333, abs=1e-3)
    assert summary["avg_latency_ms"] == pytest.approx(433.33, abs=0.1)
    assert summary["p95_latency_ms"] == pytest.approx(920.0, abs=0.1)
    assert summary["total_tokens"] == 700
    assert summary["total_cost_usd"] == pytest.approx(0.0153, abs=1e-5)

    # Filtered summary
    sess_summary = client.get("/api/observability/summary?session_id=sess-2").json()
    assert sess_summary["total_traces"] == 1
    assert sess_summary["error_count"] == 0

    # User isolation: user-b cannot read user-a's trace or see it in list/summary
    app_b = _build_test_app(user=user_b)
    client_b = TestClient(app_b)
    assert client_b.get(f"/api/observability/traces/{saved1.id}").status_code == 404
    assert client_b.get("/api/observability/traces").json()["total"] == 0
    assert client_b.get("/api/observability/summary").json()["total_traces"] == 0

    # Public observability health probe
    health_resp = client.get("/api/observability/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["database"]["backend"] == "memory"
    assert health["langfuse"]["configured"] is False
    assert health["uptime_seconds"] >= 0.0
