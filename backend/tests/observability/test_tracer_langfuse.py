"""Tests for async `Tracer`, nested spans, persistence, and `LangfuseClient`."""

from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest

from app.core.database import InMemoryDatabase
from app.core.schemas import ModelTier, SpanRecord, TraceRecord
from app.observability.langfuse_client import LangfuseClient
from app.observability.logging import get_trace_id
from app.observability.redaction import REDACTED
from app.observability.tracer import Tracer, start_span, start_trace


async def test_tracer_records_nested_spans_timing_usage_and_persists() -> None:
    db = InMemoryDatabase()
    lf = LangfuseClient()  # disabled no-op
    tracer = Tracer(db=db, langfuse=lf)

    async with tracer.start_trace(
        "rag.query",
        user_id="user-1",
        session_id="sess-9",
        input_summary="Query with Bearer secret_bearer_token_999",
        metadata={"api_key": "gsk_secretvalue12345678", "env": "test"},
    ) as trace:
        assert get_trace_id() == trace.record.id

        async with start_span(
            "agent.loop",
            span_type="agent",
            input_data={"prompt": "Find Q4 revenue"},
        ) as agent_span:
            async with start_span(
                "hybrid.retrieve",
                span_type="retrieval",
                input_data={"top_k": 5},
            ) as ret_span:
                await asyncio.sleep(0.01)
                ret_span.set_output({"hits": 5})

            async with start_span(
                "llm.synthesize",
                span_type="llm",
                input_data={"authorization": "Bearer abcdefghijklmno"},
            ) as llm_span:
                await asyncio.sleep(0.01)
                llm_span.set_usage(
                    prompt_tokens=150,
                    completion_tokens=50,
                    cost_usd=0.00042,
                    model="llama-3.1-8b-instant",
                    provider="groq",
                    model_tier=ModelTier.SMALL,
                )
                llm_span.set_output({"answer": "Revenue grew 20%."})

            agent_span.set_output({"steps": 2})

        trace.set_output("Revenue grew 20% with key sk-ant-should-redact-123456")

    assert get_trace_id() is None
    assert trace.persisted is True
    assert trace.langfuse_result is not None
    assert trace.langfuse_result.exported is False
    assert trace.langfuse_result.reason == "langfuse_not_configured"

    stored = await db.get("traces", "user-1", trace.record.id)
    assert stored is not None
    record = TraceRecord.model_validate(stored)

    assert record.status == "ok"
    assert record.latency_ms >= 15.0
    assert record.prompt_tokens == 150
    assert record.completion_tokens == 50
    assert record.total_tokens == 200
    assert record.cost_usd == pytest.approx(0.00042)
    assert record.model_tier == ModelTier.SMALL
    assert record.provider == "groq"
    assert record.model == "llama-3.1-8b-instant"

    # Secret redaction verification
    assert "secret_bearer_token_999" not in record.input_summary
    assert "sk-ant-should-redact-123456" not in record.output_summary
    assert record.metadata["api_key"] == REDACTED
    assert record.metadata["env"] == "test"

    # Span nesting and "agent" span_type normalization
    assert len(record.spans) == 3
    by_name = {span.name: span for span in record.spans}
    assert by_name["agent.loop"].span_type == "workflow"
    assert by_name["agent.loop"].output_data["original_span_type"] == "agent"
    assert by_name["hybrid.retrieve"].parent_id == by_name["agent.loop"].id
    assert by_name["llm.synthesize"].parent_id == by_name["agent.loop"].id
    assert by_name["llm.synthesize"].input_data["authorization"] == REDACTED
    assert by_name["llm.synthesize"].latency_ms >= 5.0


async def test_tracer_captures_error_and_reraises() -> None:
    db = InMemoryDatabase()
    lf = LangfuseClient()

    with pytest.raises(ValueError, match="boom"):
        async with start_trace("failing.run", user_id="user-err", db=db, langfuse=lf) as trace:
            async with start_span("tool.exec", span_type="tool"):
                raise ValueError("boom with sk-12345678901234567890")

    rows = await db.list("traces", "user-err")
    assert len(rows) == 1
    record = TraceRecord.model_validate(rows[0])
    assert record.id == trace.record.id
    assert record.status == "error"
    assert "sk-12345678901234567890" not in str(record.metadata.get("error", ""))
    assert record.spans[0].status == "error"
    assert "sk-12345678901234567890" not in (record.spans[0].error or "")
    assert REDACTED in (record.spans[0].error or "")


async def test_langfuse_disabled_is_noop() -> None:
    client = LangfuseClient(public_key="", secret_key="", host="https://cloud.langfuse.com")
    assert client.enabled is False

    trace = TraceRecord(user_id="u1", name="noop.trace")
    result = await client.export_trace(trace)
    assert result.exported is False
    assert result.event_count == 0
    assert result.reason == "langfuse_not_configured"

    health = await client.check_health()
    assert health["configured"] is False
    assert health["status"] == "disabled"


async def test_langfuse_mocked_ingestion_and_error_handling() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.url.path == "/api/public/ingestion":
            return httpx.Response(207, json={"successes": [], "errors": []})
        if request.url.path == "/api/public/health":
            return httpx.Response(200, json={"status": "OK"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = LangfuseClient(
        public_key="pk-lf-test-key",
        secret_key="sk-lf-test-secret",
        host="https://langfuse.example.com",
        transport=transport,
    )
    assert client.enabled is True

    trace = TraceRecord(
        user_id="u1",
        name="agent.run",
        session_id="s1",
        input_summary="prompt with Bearer token_abcdef123456789",
        output_summary="ok",
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
        cost_usd=0.001,
        spans=[
            SpanRecord(
                name="gen",
                span_type="llm",
                output_data={
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                    "model": "llama-3.1-8b-instant",
                },
            ),
            SpanRecord(
                name="search",
                span_type="retrieval",
                input_data={"api_key": "nvapi-should-redact-123456"},
            ),
        ],
    )

    result = await client.export_trace(trace)
    assert result.exported is True
    assert result.status_code == 207
    assert result.event_count == 3

    req = captured[0]
    expected_basic = base64.b64encode(b"pk-lf-test-key:sk-lf-test-secret").decode("ascii")
    assert req.headers["authorization"] == f"Basic {expected_basic}"
    assert str(req.url) == "https://langfuse.example.com/api/public/ingestion"

    body = json.loads(req.content.decode("utf-8"))
    event_types = [ev["type"] for ev in body["batch"]]
    assert event_types == ["trace-create", "generation-create", "span-create"]
    assert "token_abcdef123456789" not in body["batch"][0]["body"]["input"]
    assert body["batch"][2]["body"]["input"]["api_key"] == REDACTED

    health = await client.check_health()
    assert health["configured"] is True
    assert health["status"] == "ok"

    # Simulate HTTP failure -> graceful exported=False
    failing_transport = httpx.MockTransport(
        lambda _req: httpx.Response(503, text="service unavailable")
    )
    failing_client = LangfuseClient(
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        host="https://langfuse.example.com",
        transport=failing_transport,
    )
    fail_result = await failing_client.export_trace(trace)
    assert fail_result.exported is False
    assert fail_result.status_code == 503
    assert fail_result.reason == "http_error"
