"""Cross-domain end-to-end integration tests against the real wired `app.main:app`.

Verifies public health probes, auth fail-closed 401 `ApiError` envelopes, CORS
headers (including exposed headers), rate-limit headers, OpenAPI integrity,
User A vs User B isolation across all domains, cross-domain RAG -> ReAct ->
HITL pause/resume, Router, Observability redaction & summary, Memory short/long
isolation, Evals + Debate, and the idempotent Automation Lead workflow.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.database import InMemoryDatabase, reset_db
from app.llm.base import LLMClient, ProviderError
from app.main import app, create_app

TEST_JWT_SECRET = "agentforge-integration-test-secret-0123456789"
USER_A_ID = "11111111-1111-1111-1111-111111111111"
USER_B_ID = "22222222-2222-2222-2222-222222222222"


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _mint_hs256_jwt(
    user_id: str,
    email: str,
    *,
    secret: str = TEST_JWT_SECRET,
    exp_offset_seconds: int = 3600,
    role: str = "user",
) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "exp": int(time.time()) + exp_offset_seconds,
        "user_metadata": {"display_name": email.split("@")[0]},
    }
    header_b64 = _b64url(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url(sig)}"


def _auth_headers(user_id: str, email: str) -> dict[str, str]:
    token = _mint_hs256_jwt(user_id, email)
    return {"Authorization": f"Bearer {token}"}


def _parse_sse_frames(body: str) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for raw_block in body.replace("\r\n", "\n").split("\n\n"):
        block = raw_block.strip()
        if not block:
            continue
        event_name = "message"
        data_lines: list[str] = []
        event_id: str | None = None
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
            elif line.startswith("id:"):
                event_id = line[3:].strip()
        raw_data = "\n".join(data_lines)
        parsed_data = json.loads(raw_data) if raw_data else {}
        frames.append({"event": event_name, "data": parsed_data, "id": event_id})
    return frames


@pytest.fixture
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemoryDatabase]:
    """Configure deterministic offline settings and a fresh in-memory database."""
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "false")
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "")
    monkeypatch.setenv("SUPABASE_JWT_SECRET", TEST_JWT_SECRET)
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("NIM_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")

    get_settings.cache_clear()
    # Ensure cached global LLMClient singleton picks up empty API keys for offline determinism
    import app.llm.base as llm_base

    old_llm = llm_base._llm_client_instance
    llm_base._llm_client_instance = None

    db = InMemoryDatabase()
    reset_db(db)
    try:
        yield db
    finally:
        reset_db(None)
        llm_base._llm_client_instance = old_llm
        get_settings.cache_clear()


@pytest.fixture
def client(isolated_env: InMemoryDatabase) -> Iterator[TestClient]:
    """Return a TestClient bound to the real module-level `app.main:app`."""
    _ = isolated_env
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def user_a_headers() -> dict[str, str]:
    return _auth_headers(USER_A_ID, "alice@agentforge.test")


@pytest.fixture
def user_b_headers() -> dict[str, str]:
    return _auth_headers(USER_B_ID, "bob@agentforge.test")


def _assert_api_error_shape(response_json: dict[str, Any]) -> None:
    assert "code" in response_json and isinstance(response_json["code"], str)
    assert "message" in response_json and isinstance(response_json["message"], str)
    assert "details" in response_json and isinstance(response_json["details"], dict)


# ============================================================================
# Public Health, Security Headers, CORS, Rate Limiting & OpenAPI Integrity
# ============================================================================


class TestAppContractsAndMiddleware:
    def test_public_health_endpoints_return_200_with_request_id(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.headers.get("X-Request-ID")
        body = resp.json()
        assert body["status"] == "ok"
        assert body["database_backend"] == "memory"
        assert isinstance(body["configured_providers"], dict)

        custom_req_id = "e2e-trace-req-123"
        obs_resp = client.get(
            "/api/observability/health",
            headers={"X-Request-ID": custom_req_id},
        )
        assert obs_resp.status_code == 200
        assert obs_resp.headers.get("X-Request-ID") == custom_req_id
        obs_body = obs_resp.json()
        assert obs_body["status"] == "ok"
        assert obs_body["database"]["backend"] == "memory"
        assert "langfuse" in obs_body

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/api/rag/documents"),
            ("GET", "/api/agents/tools"),
            ("POST", "/api/agents/run"),
            ("POST", "/api/router/route"),
            ("GET", "/api/router/costs/summary"),
            ("GET", "/api/observability/traces"),
            ("GET", "/api/observability/summary"),
            ("GET", "/api/memory/items"),
            ("GET", "/api/approvals"),
            ("GET", "/api/evals/datasets"),
            ("GET", "/api/automations"),
            ("GET", "/api/leads"),
        ],
    )
    def test_unauthenticated_protected_endpoints_fail_closed_401(
        self, client: TestClient, method: str, path: str
    ) -> None:
        kwargs: dict[str, Any] = {}
        if method == "POST":
            kwargs["json"] = {"prompt": "hello"}
        resp = client.request(method, path, **kwargs)
        assert resp.status_code == 401
        assert resp.headers.get("X-Request-ID")
        _assert_api_error_shape(resp.json())

    def test_cors_headers_and_exposed_headers_for_vite_origin(self, client: TestClient) -> None:
        origin = "http://localhost:5173"
        preflight = client.options(
            "/api/router/route",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization,Content-Type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == origin
        assert preflight.headers.get("access-control-allow-credentials") == "true"

        actual = client.get("/health", headers={"Origin": origin})
        assert actual.status_code == 200
        assert actual.headers.get("access-control-allow-origin") == origin
        exposed = {
            h.strip().lower()
            for h in actual.headers.get("access-control-expose-headers", "").split(",")
            if h.strip()
        }
        expected_exposed = {
            "x-request-id",
            "x-ratelimit-limit",
            "x-ratelimit-remaining",
            "x-ratelimit-reset",
            "retry-after",
            "x-idempotency-replayed",
        }
        assert expected_exposed.issubset(exposed)

    def test_rate_limit_headers_present_on_api_routes(
        self, client: TestClient, user_a_headers: dict[str, str]
    ) -> None:
        resp = client.get("/api/router/providers/health", headers=user_a_headers)
        assert resp.status_code == 200
        assert resp.headers.get("X-Request-ID")
        assert int(resp.headers["X-RateLimit-Limit"]) > 0
        assert int(resp.headers["X-RateLimit-Remaining"]) >= 0
        # Note: `RateLimitMiddleware` currently emits X-RateLimit-Reset on 429 responses only.
        if "X-RateLimit-Reset" in resp.headers:
            assert int(resp.headers["X-RateLimit-Reset"]) >= 0

    def test_openapi_schema_has_all_domains_and_no_duplicates(self, client: TestClient) -> None:
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()
        paths: dict[str, dict[str, Any]] = schema["paths"]

        required_prefixes = [
            "/health",
            "/api/rag/",
            "/api/agents/",
            "/api/router/",
            "/api/observability/",
            "/api/memory/",
            "/api/approvals",
            "/api/evals/",
            "/api/debate/",
            "/api/automations",
            "/api/leads",
        ]
        for prefix in required_prefixes:
            assert any(p.startswith(prefix) for p in paths), f"Missing OpenAPI prefix: {prefix}"

        seen_op_ids: set[str] = set()
        seen_method_paths: set[tuple[str, str]] = set()
        for path, methods in paths.items():
            for method, op in methods.items():
                key = (method.lower(), path)
                assert key not in seen_method_paths, f"Duplicate route: {key}"
                seen_method_paths.add(key)
                op_id = op.get("operationId")
                assert op_id, f"Missing operationId on {key}"
                assert op_id not in seen_op_ids, f"Duplicate operationId: {op_id}"
                seen_op_ids.add(op_id)

    def test_dev_auth_bypass_only_active_in_development(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APP_ENV", "development")
        monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
        monkeypatch.setenv("SUPABASE_JWT_SECRET", "")
        monkeypatch.setenv("SUPABASE_URL", "")
        get_settings.cache_clear()
        reset_db(InMemoryDatabase())

        dev_app = create_app()
        with TestClient(dev_app) as c:
            ok_resp = c.get("/api/memory/items")
            assert ok_resp.status_code == 200

        monkeypatch.setenv("APP_ENV", "production")
        monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
        get_settings.cache_clear()
        prod_app = create_app()
        with TestClient(prod_app) as c:
            denied = c.get("/api/memory/items")
            assert denied.status_code == 401
            _assert_api_error_shape(denied.json())

        get_settings.cache_clear()
        reset_db(None)

    def test_provider_error_handler_returns_api_error_json(
        self, isolated_env: InMemoryDatabase, user_a_headers: dict[str, str]
    ) -> None:
        _ = isolated_env
        test_app = create_app()

        @test_app.get("/_test/provider-error")
        async def _boom() -> None:
            raise ProviderError(
                "Upstream 503",
                provider="groq",
                status_code=503,
                retryable=True,
            )

        with TestClient(test_app) as c:
            resp = c.get("/_test/provider-error", headers=user_a_headers)
            assert resp.status_code == 503
            body = resp.json()
            _assert_api_error_shape(body)
            assert body["code"] == "provider_error"
            assert body["details"]["provider"] == "groq"
            assert body["details"]["retryable"] is True


# ============================================================================
# Full Cross-Domain Flow & User A vs User B Isolation
# ============================================================================


class TestFullCrossDomainE2E:
    def test_rag_react_and_hitl_cross_domain_with_user_isolation(
        self,
        client: TestClient,
        user_a_headers: dict[str, str],
        user_b_headers: dict[str, str],
    ) -> None:
        # 1. User A uploads a policy document into RAG.
        doc_text = (
            "AgentForge Refund Policy\n\n"
            "Enterprise customers receive a full 30-day refund guarantee on annual plans. "
            "Support escalation for Severity 1 incidents guarantees a 15-minute response SLA. "
            "The primary onboarding contact is operations@agentforge.example."
        )
        upload = client.post(
            "/api/rag/documents",
            files={"file": ("refund_policy.md", doc_text.encode("utf-8"), "text/markdown")},
            headers=user_a_headers,
        )
        assert upload.status_code == 201, upload.text
        doc_a = upload.json()
        doc_id = doc_a["id"]
        assert doc_a["user_id"] == USER_A_ID
        assert doc_a["chunk_count"] >= 1

        # User A lists documents & chunks
        docs_a = client.get("/api/rag/documents", headers=user_a_headers)
        assert docs_a.status_code == 200
        assert any(d["id"] == doc_id for d in docs_a.json()["items"])

        chunks_a = client.get(f"/api/rag/documents/{doc_id}/chunks", headers=user_a_headers)
        assert chunks_a.status_code == 200
        assert chunks_a.json()["total"] >= 1

        # User A queries with grounded citations
        rag_hit = client.post(
            "/api/rag/query",
            json={"query": "What is the refund guarantee on annual plans?", "top_k": 3},
            headers=user_a_headers,
        )
        assert rag_hit.status_code == 200, rag_hit.text
        hit_body = rag_hit.json()
        assert "30-day" in hit_body["answer"] or "refund" in hit_body["answer"].lower()
        assert len(hit_body["citations"]) >= 1
        assert hit_body["citations"][0]["document_id"] == doc_id

        # User A queries unrelated topic -> exact fallback message
        rag_miss = client.post(
            "/api/rag/query",
            json={"query": "What is the orbital eccentricity of Neptune in 2049?", "top_k": 3},
            headers=user_a_headers,
        )
        assert rag_miss.status_code == 200
        assert rag_miss.json()["answer"] == "Not found in the uploaded documents."
        assert rag_miss.json()["citations"] == []

        # User B CANNOT read, list chunks, query, or delete User A's document
        assert client.get(f"/api/rag/documents/{doc_id}", headers=user_b_headers).status_code == 404
        assert (
            client.get(f"/api/rag/documents/{doc_id}/chunks", headers=user_b_headers).status_code
            == 404
        )
        assert (
            client.delete(f"/api/rag/documents/{doc_id}", headers=user_b_headers).status_code == 404
        )
        docs_b = client.get("/api/rag/documents", headers=user_b_headers)
        assert docs_b.status_code == 200
        assert all(d["id"] != doc_id for d in docs_b.json()["items"])

        rag_b = client.post(
            "/api/rag/query",
            json={"query": "What is the refund guarantee on annual plans?", "top_k": 3},
            headers=user_b_headers,
        )
        assert rag_b.status_code == 200
        assert rag_b.json()["answer"] == "Not found in the uploaded documents."

        # 2. ReAct Agent: tools discovery, calculator, cross-domain rag_search, SSE streaming
        tools_resp = client.get("/api/agents/tools", headers=user_a_headers)
        assert tools_resp.status_code == 200
        tool_names = {t["name"] for t in tools_resp.json()}
        assert {"calculator", "rag_search", "send_email_draft", "db_read", "web_search"}.issubset(
            tool_names
        )

        calc_run = client.post(
            "/api/agents/run",
            json={"prompt": "Please calculate 25 * 4 + 17"},
            headers=user_a_headers,
        )
        assert calc_run.status_code == 200, calc_run.text
        calc_body = calc_run.json()
        assert calc_body["status"] == "completed"
        assert "117" in calc_body["final_answer"]
        assert any(
            s.get("tool_call") and s["tool_call"]["tool_name"] == "calculator"
            for s in calc_body["steps"]
        )

        # ReAct agent rag_search sees User A's uploaded document
        rag_agent_a = client.post(
            "/api/agents/run",
            json={"prompt": "Search my uploaded documents for the refund policy SLA"},
            headers=user_a_headers,
        )
        assert rag_agent_a.status_code == 200, rag_agent_a.text
        rag_agent_a_body = rag_agent_a.json()
        assert rag_agent_a_body["status"] == "completed"
        rag_steps_a = [
            s["tool_call"]
            for s in rag_agent_a_body["steps"]
            if s.get("tool_call") and s["tool_call"]["tool_name"] == "rag_search"
        ]
        assert len(rag_steps_a) == 1
        assert rag_steps_a[0]["output"]["count"] >= 1
        assert any(
            r["document_id"] == doc_id for r in rag_steps_a[0]["output"]["results"]
        )

        # ReAct agent rag_search for User B MUST NOT see User A's document
        rag_agent_b = client.post(
            "/api/agents/run",
            json={"prompt": "Search my uploaded documents for the refund policy SLA"},
            headers=user_b_headers,
        )
        assert rag_agent_b.status_code == 200
        rag_steps_b = [
            s["tool_call"]
            for s in rag_agent_b.json()["steps"]
            if s.get("tool_call") and s["tool_call"]["tool_name"] == "rag_search"
        ]
        assert len(rag_steps_b) == 1
        assert rag_steps_b[0]["output"]["count"] == 0

        # SSE stream returns valid event envelope
        stream_resp = client.post(
            "/api/agents/stream",
            json={"prompt": "Calculate 12 * 12"},
            headers=user_a_headers,
        )
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/event-stream")
        frames = _parse_sse_frames(stream_resp.text)
        event_types = [f["event"] for f in frames]
        assert "step" in event_types
        assert "tool_call" in event_types
        assert "token" in event_types
        assert event_types[-1] == "done"
        assert "144" in frames[-1]["data"]["final_answer"]

        # 3. Cross-domain HITL pause -> list in /api/approvals -> User B isolation -> edit & resume
        paused = client.post(
            "/api/agents/run",
            json={
                "prompt": (
                    "Send email to client@acme.example subject 'Contract Update' "
                    "body 'Please review the updated SLA terms.'"
                )
            },
            headers=user_a_headers,
        )
        assert paused.status_code == 200, paused.text
        paused_body = paused.json()
        assert paused_body["status"] == "paused_for_approval"
        approval_id = paused_body["pending_approval_id"]
        assert approval_id

        # Shows up in User A pending approvals
        approvals_a = client.get("/api/approvals?status=pending", headers=user_a_headers)
        assert approvals_a.status_code == 200
        assert any(a["id"] == approval_id for a in approvals_a.json()["items"])

        # Isolated from User B
        approvals_b = client.get("/api/approvals", headers=user_b_headers)
        assert approvals_b.status_code == 200
        assert all(a["id"] != approval_id for a in approvals_b.json()["items"])
        assert (
            client.get(f"/api/approvals/{approval_id}", headers=user_b_headers).status_code == 404
        )
        assert (
            client.post(
                f"/api/approvals/{approval_id}/action",
                json={"action": "approve"},
                headers=user_b_headers,
            ).status_code
            == 404
        )

        # Resume via POST /api/agents/resume/{approval_id} with edited arguments
        resumed = client.post(
            f"/api/agents/resume/{approval_id}",
            json={
                "action": "edit",
                "edited_args": {
                    "to": "vip-client@acme.example",
                    "subject": "Final Contract Update",
                    "body": "Approved SLA terms attached.",
                },
                "reviewer_note": "Updated recipient to VIP contact.",
            },
            headers=user_a_headers,
        )
        assert resumed.status_code == 200, resumed.text
        resumed_body = resumed.json()
        assert resumed_body["status"] == "completed"
        assert "vip-client@acme.example" in resumed_body["final_answer"]

        # Re-resuming resolved approval returns 409
        conflict = client.post(
            f"/api/agents/resume/{approval_id}",
            json={"action": "approve"},
            headers=user_a_headers,
        )
        assert conflict.status_code == 409

        # Trigger a second paused action and resolve directly via /api/approvals/{id}/action
        paused_2 = client.post(
            "/api/agents/run",
            json={"prompt": "Send an email draft to ops@acme.example subject 'Ping' body 'Hello'"},
            headers=user_a_headers,
        )
        assert paused_2.status_code == 200
        approval_id_2 = paused_2.json()["pending_approval_id"]
        approved_direct = client.post(
            f"/api/approvals/{approval_id_2}/action",
            json={"action": "approve", "reviewer_note": "Looks good"},
            headers=user_a_headers,
        )
        assert approved_direct.status_code == 200
        assert approved_direct.json()["status"] == "approved"

        # Cleanup: User A can delete their own document
        assert (
            client.delete(f"/api/rag/documents/{doc_id}", headers=user_a_headers).status_code == 204
        )
        assert client.get(f"/api/rag/documents/{doc_id}", headers=user_a_headers).status_code == 404

    def test_router_easy_medium_hard_and_cost_summary(
        self,
        client: TestClient,
        user_a_headers: dict[str, str],
    ) -> None:
        easy = client.post(
            "/api/router/route",
            json={"prompt": "What is 2 + 2?"},
            headers=user_a_headers,
        )
        medium = client.post(
            "/api/router/route",
            json={
                "prompt": (
                    "Summarize and compare the trade-offs between PostgreSQL pgvector "
                    "and dedicated vector databases for a multi-tenant RAG backend."
                )
            },
            headers=user_a_headers,
        )
        hard = client.post(
            "/api/router/route",
            json={
                "prompt": (
                    "Design a distributed, fault-tolerant multi-region event-driven "
                    "microservices architecture with formal consistency proofs, security "
                    "threat modeling, zero-downtime schema migration strategy, capacity "
                    "planning formulas, and complete Python + SQL reference implementation."
                )
            },
            headers=user_a_headers,
        )
        for resp in (easy, medium, hard):
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["selected_tier"] in {"small", "mid", "large"}
            assert body["difficulty"] in {"simple", "moderate", "complex"}
            assert isinstance(body["fallback_chain"], list)
            assert body["estimated_cost_usd"] >= 0.0

        assert easy.json()["difficulty"] == "simple"
        assert hard.json()["difficulty"] == "complex"
        assert hard.json()["selected_tier"] in {"mid", "large"}

        summary = client.get("/api/router/costs/summary", headers=user_a_headers)
        assert summary.status_code == 200
        assert summary.json()["total_requests"] >= 0

        costs = client.get("/api/router/costs", headers=user_a_headers)
        assert costs.status_code == 200
        assert "items" in costs.json()

    def test_observability_traces_summary_and_secret_redaction(
        self,
        client: TestClient,
        user_a_headers: dict[str, str],
        user_b_headers: dict[str, str],
    ) -> None:
        raw_secret = "sk-proj-supersecretvalue1234567890abcdef"
        raw_bearer = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.secretpayload.sig"

        create_ok = client.post(
            "/api/observability/traces",
            json={
                "user_id": USER_A_ID,
                "name": "e2e_rag_pipeline",
                "session_id": "sess-e2e-1",
                "input_summary": f"Call with {raw_secret} and {raw_bearer}",
                "output_summary": "Returned api_key=my_top_secret_987654",
                "status": "ok",
                "model_tier": "small",
                "provider": "groq",
                "model": "llama-3.1-8b-instant",
                "prompt_tokens": 120,
                "completion_tokens": 80,
                "total_tokens": 200,
                "cost_usd": 0.0005,
                "latency_ms": 150.0,
            },
            headers=user_a_headers,
        )
        assert create_ok.status_code == 201, create_ok.text
        trace = create_ok.json()
        trace_id = trace["id"]

        # Verify secrets are redacted in both creation response and subsequent GET
        assert raw_secret not in trace["input_summary"]
        assert "supersecretvalue" not in trace["input_summary"]
        assert "secretpayload" not in trace["input_summary"]
        assert "my_top_secret_987654" not in trace["output_summary"]

        fetched = client.get(f"/api/observability/traces/{trace_id}", headers=user_a_headers)
        assert fetched.status_code == 200
        assert raw_secret not in fetched.json()["input_summary"]

        # User B isolation
        assert (
            client.get(f"/api/observability/traces/{trace_id}", headers=user_b_headers).status_code
            == 404
        )

        # Insert an error trace to test summary aggregation
        create_err = client.post(
            "/api/observability/traces",
            json={
                "user_id": USER_A_ID,
                "name": "e2e_error_trace",
                "session_id": "sess-e2e-1",
                "input_summary": "error call",
                "output_summary": "timeout",
                "status": "error",
                "model_tier": "large",
                "prompt_tokens": 50,
                "completion_tokens": 0,
                "total_tokens": 50,
                "cost_usd": 0.001,
                "latency_ms": 450.0,
            },
            headers=user_a_headers,
        )
        assert create_err.status_code == 201

        listed = client.get(
            "/api/observability/traces",
            params={"session_id": "sess-e2e-1"},
            headers=user_a_headers,
        )
        assert listed.status_code == 200
        assert listed.json()["total"] == 2

        summary = client.get(
            "/api/observability/summary",
            params={"session_id": "sess-e2e-1"},
            headers=user_a_headers,
        )
        assert summary.status_code == 200
        s = summary.json()
        assert s["total_traces"] == 2
        assert s["error_count"] == 1
        assert s["error_rate"] == 0.5
        assert s["total_tokens"] == 250
        assert s["avg_latency_ms"] == 300.0
        assert s["p95_latency_ms"] > 300.0

        # User B summary sees zero of User A's traces
        summary_b = client.get("/api/observability/summary", headers=user_b_headers)
        assert summary_b.status_code == 200
        assert summary_b.json()["total_traces"] == 0

    def test_memory_short_and_long_isolation(
        self,
        client: TestClient,
        user_a_headers: dict[str, str],
        user_b_headers: dict[str, str],
    ) -> None:
        # Short-term conversation isolation
        conv = client.post(
            "/api/memory/conversations",
            json={"title": "Architecture Planning", "model_tier": "mid"},
            headers=user_a_headers,
        )
        assert conv.status_code == 201
        conv_id = conv.json()["id"]

        assert (
            client.get(f"/api/memory/conversations/{conv_id}", headers=user_a_headers).status_code
            == 200
        )
        assert (
            client.get(f"/api/memory/conversations/{conv_id}", headers=user_b_headers).status_code
            == 404
        )
        assert (
            client.delete(
                f"/api/memory/conversations/{conv_id}", headers=user_b_headers
            ).status_code
            == 404
        )

        # Long-term memory isolation
        mem = client.post(
            "/api/memory/items",
            json={
                "content": "Alice prefers concise TypeScript code reviews and dark mode.",
                "memory_type": "long",
                "conversation_id": conv_id,
                "importance": 0.9,
            },
            headers=user_a_headers,
        )
        assert mem.status_code == 201
        mem_id = mem.json()["id"]

        # User A finds it via semantic search
        search_a = client.post(
            "/api/memory/search",
            json={"query": "TypeScript code review preferences", "top_k": 5},
            headers=user_a_headers,
        )
        assert search_a.status_code == 200
        assert any(item["id"] == mem_id for item in search_a.json()["items"])

        # User B cannot search, list, or delete User A's memory
        search_b = client.post(
            "/api/memory/search",
            json={"query": "TypeScript code review preferences", "top_k": 5},
            headers=user_b_headers,
        )
        assert search_b.status_code == 200
        assert all(item["id"] != mem_id for item in search_b.json()["items"])

        items_b = client.get("/api/memory/items", headers=user_b_headers)
        assert items_b.status_code == 200
        assert all(item["id"] != mem_id for item in items_b.json()["items"])

        assert (
            client.delete(f"/api/memory/items/{mem_id}", headers=user_b_headers).status_code == 404
        )
        assert (
            client.delete(f"/api/memory/items/{mem_id}", headers=user_a_headers).status_code == 204
        )

    def test_evals_datasets_run_trends_and_debate(
        self,
        client: TestClient,
        user_a_headers: dict[str, str],
        user_b_headers: dict[str, str],
    ) -> None:
        datasets = client.get("/api/evals/datasets", headers=user_a_headers)
        assert datasets.status_code == 200
        ds_list = datasets.json()
        assert len(ds_list) >= 1
        ds_name = ds_list[0]["name"]

        run = client.post(
            "/api/evals/run",
            json={"dataset_name": ds_name, "model_tier": "small"},
            headers=user_a_headers,
        )
        assert run.status_code == 200, run.text
        run_body = run.json()
        run_id = run_body["id"]
        assert run_body["status"] == "completed"
        assert run_body["case_count"] >= 1
        assert 0.0 <= run_body["scores"]["overall"] <= 1.0

        # User B isolation on eval runs
        assert client.get(f"/api/evals/runs/{run_id}", headers=user_b_headers).status_code == 404

        trends = client.get(
            "/api/evals/trends",
            params={"dataset_name": ds_name},
            headers=user_a_headers,
        )
        assert trends.status_code == 200
        assert any(pt["run_id"] == run_id for pt in trends.json())

        debate = client.post(
            "/api/debate/run",
            json={
                "topic": "Should AgentForge default to hybrid search over pure vector search?",
                "rounds": 2,
                "debater_tier": "small",
                "judge_tier": "mid",
            },
            headers=user_a_headers,
        )
        assert debate.status_code == 200, debate.text
        debate_body = debate.json()
        assert len(debate_body["rounds"]) == 2
        assert debate_body["verdict"]["winner"] in {"proponent", "opponent", "draw"}

    def test_automation_lead_workflow_idempotency_and_hitl_draft(
        self,
        client: TestClient,
        user_a_headers: dict[str, str],
        user_b_headers: dict[str, str],
    ) -> None:
        # 1. Fetch built-in lead qualification workflow template
        tpl = client.get(
            "/api/automations/templates/lead-qualification",
            headers=user_a_headers,
        )
        assert tpl.status_code == 200, tpl.text
        tpl_body = tpl.json()

        # 2. Create the automation
        created = client.post(
            "/api/automations",
            json=tpl_body,
            headers=user_a_headers,
        )
        assert created.status_code == 201, created.text
        auto_id = created.json()["id"]

        # 3. Trigger with idempotency_key
        idem_key = "e2e-lead-idem-001"
        payload = {
            "event": "lead.inbound",
            "idempotency_key": idem_key,
            "data": {
                "name": "Maya Chen",
                "email": "maya.chen@acme-enterprise.io",
                "company": "Acme Enterprise",
                "role": "VP of Engineering",
                "source": "demo",
                "notes": "Enterprise rollout with active Q2 budget, SOC2 and API integration.",
            },
        }
        first = client.post(
            f"/api/automations/{auto_id}/trigger",
            json=payload,
            headers=user_a_headers,
        )
        assert first.status_code == 200, first.text
        first_run = first.json()
        assert first_run["status"] == "succeeded"
        assert first.headers.get("X-Idempotency-Replayed") is None

        # 4. Replay with exact same idempotency_key
        replay = client.post(
            f"/api/automations/{auto_id}/trigger",
            json=payload,
            headers=user_a_headers,
        )
        assert replay.status_code == 200, replay.text
        assert replay.headers.get("X-Idempotency-Replayed") == "true"
        assert replay.json()["id"] == first_run["id"]

        # 5. Lead created once in /api/leads
        leads_a = client.get("/api/leads", headers=user_a_headers)
        assert leads_a.status_code == 200
        matching_leads = [
            lead
            for lead in leads_a.json()["items"]
            if lead["email"] == "maya.chen@acme-enterprise.io"
        ]
        assert len(matching_leads) == 1
        assert matching_leads[0]["tier"] in {"hot", "warm", "cold"}
        assert matching_leads[0]["score"] is not None

        # 6. Pending HITL outreach draft created once in /api/approvals
        approvals_a = client.get("/api/approvals?status=pending", headers=user_a_headers)
        assert approvals_a.status_code == 200
        outreach_approvals = [
            a
            for a in approvals_a.json()["items"]
            if a.get("tool_args", {}).get("to") == "maya.chen@acme-enterprise.io"
        ]
        assert len(outreach_approvals) == 1

        # 7. User B cannot see User A's automation, run history, lead, or outreach approval
        assert client.get(f"/api/automations/{auto_id}", headers=user_b_headers).status_code == 404
        assert (
            client.get(f"/api/automations/{auto_id}/runs", headers=user_b_headers).status_code
            == 404
        )
        leads_b = client.get("/api/leads", headers=user_b_headers)
        assert leads_b.status_code == 200
        assert all(
            lead["email"] != "maya.chen@acme-enterprise.io" for lead in leads_b.json()["items"]
        )
        approvals_b = client.get("/api/approvals", headers=user_b_headers)
        assert approvals_b.status_code == 200
        assert all(
            a["id"] != outreach_approvals[0]["id"] for a in approvals_b.json()["items"]
        )
