"""Unit tests for `app.react.tools`: AST calculator, allowlist, DB/RAG/web tools."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.core.database import InMemoryDatabase
from app.core.schemas import ToolDefinition, ToolParameter
from app.react.tools import (
    RegisteredTool,
    ToolContext,
    ToolRegistry,
    _deterministic_embedding,
    build_default_registry,
    safe_calculate,
)


def test_calculator_valid_expressions() -> None:
    assert safe_calculate("2 + 3 * 4")["result"] == 14
    assert safe_calculate("(10 + 5) / 3")["result"] == 5
    assert safe_calculate("sqrt(144) + pow(2, 3)")["result"] == 20
    assert safe_calculate("round(pi, 2)")["result"] == 3.14
    assert safe_calculate("-7 + abs(-3)")["result"] == -4
    assert safe_calculate("10 // 3")["result"] == 3
    assert safe_calculate("10 % 4")["result"] == 2


@pytest.mark.parametrize(
    "unsafe_expr",
    [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "eval('1+1')",
        "exec('x=1')",
        "(lambda x: x)(1)",
        "[x for x in range(5)]",
        "pi.__class__",
        "().__class__.__base__.__subclasses__()",
        "9 ** 9 ** 9",
        "2 ** 5000",
        "1 / 0",
        "True + 1",
        "'abc' + 'def'",
        "sqrt(-4)",
        "log(0)",
        "unknown_func(1)",
        "round(1.23, ndigits=1)",
        "",
    ],
)
def test_calculator_rejects_unsafe_and_invalid_expressions(unsafe_expr: str) -> None:
    with pytest.raises(ValueError):
        safe_calculate(unsafe_expr)


def test_tool_registry_allowlist_and_json_schema() -> None:
    registry = build_default_registry()
    defs = registry.list_definitions()
    names = {d.name for d in defs}
    assert {"web_search", "calculator", "db_read", "rag_search", "send_email_draft"} == names

    # Narrowing allowed tools works; expanding cannot bypass allowlist.
    narrowed = registry.list_definitions(enabled_tools=["calculator", "evil_shell"])
    assert [d.name for d in narrowed] == ["calculator"]

    # Attempting to register a tool outside the allowlist fails closed.
    async def noop(args: dict[str, object], ctx: ToolContext) -> dict[str, object]:
        return {"ok": True}

    with pytest.raises(ValueError, match="allowlist"):
        registry.register(
            RegisteredTool(
                definition=ToolDefinition(name="shell_exec", description="Blocked"),
                handler=noop,
            )
        )

    schema = registry.get_json_schema("calculator")
    assert schema["parameters"]["type"] == "object"
    assert schema["parameters"]["additionalProperties"] is False
    assert schema["parameters"]["required"] == ["expression"]


@pytest.mark.asyncio
async def test_registry_executes_validates_and_times_out() -> None:
    db = InMemoryDatabase()

    async def slow_handler(args: dict[str, object], ctx: ToolContext) -> dict[str, object]:
        await asyncio.sleep(0.5)
        return {"done": True}

    custom_registry = ToolRegistry(allowed_tools={"slow_tool"})
    custom_registry.register(
        RegisteredTool(
            definition=ToolDefinition(
                name="slow_tool",
                description="Slow test tool",
                parameters=[
                    ToolParameter(name="count", type="integer", description="Count", required=True)
                ],
            ),
            handler=slow_handler,
            timeout_seconds=0.05,
        )
    )

    # Disallowed tool returns structured error rather than raising.
    blocked = await custom_registry.execute("shell_exec", {}, user_id="u1", db=db)
    assert blocked.error is not None
    assert "allowlist" in blocked.error.lower()

    # Bool must be rejected for integer parameter.
    bad_type = await custom_registry.execute("slow_tool", {"count": True}, user_id="u1", db=db)
    assert bad_type.error is not None
    assert "integer" in bad_type.error

    # Unknown parameter rejected.
    unknown_arg = await custom_registry.execute("slow_tool", {"count": 1, "extra": 2}, user_id="u1", db=db)
    assert unknown_arg.error is not None
    assert "Unknown argument" in unknown_arg.error

    # Timeout returns structured error.
    timed_out = await custom_registry.execute("slow_tool", {"count": 1}, user_id="u1", db=db)
    assert timed_out.error is not None
    assert "timed out" in timed_out.error.lower()


@pytest.mark.asyncio
async def test_db_read_strict_allowlist_user_isolation_and_secret_stripping() -> None:
    db = InMemoryDatabase()
    registry = build_default_registry()

    await db.insert(
        "automations",
        "user-a",
        {"id": "auto-1", "name": "Lead Alert", "webhook_secret": "TOP_SECRET_123", "is_active": True},
    )
    await db.insert(
        "automations",
        "user-b",
        {"id": "auto-2", "name": "Other User Auto", "webhook_secret": "OTHER_SECRET", "is_active": True},
    )

    # User A sees only their own record and webhook_secret is stripped.
    rec_a = await registry.execute(
        "db_read",
        {"table": "automations", "limit": 10},
        user_id="user-a",
        db=db,
    )
    assert rec_a.error is None
    assert rec_a.output["count"] == 1
    row = rec_a.output["rows"][0]
    assert row["id"] == "auto-1"
    assert "webhook_secret" not in row

    # User A cannot fetch User B's record by ID.
    cross_user = await registry.execute(
        "db_read",
        {"table": "automations", "record_id": "auto-2"},
        user_id="user-a",
        db=db,
    )
    assert cross_user.error is None
    assert cross_user.output["count"] == 0

    # Blocked admin/users table.
    blocked_users = await registry.execute(
        "db_read",
        {"table": "users"},
        user_id="user-a",
        db=db,
    )
    assert blocked_users.error is not None
    assert "not permitted" in blocked_users.error.lower() or "must be one of" in blocked_users.error.lower()

    # Blocked sensitive filter column.
    bad_filter = await registry.execute(
        "db_read",
        {"table": "automations", "filters": {"webhook_secret": "x"}},
        user_id="user-a",
        db=db,
    )
    assert bad_filter.error is not None
    assert "not permitted" in bad_filter.error.lower()


@pytest.mark.asyncio
async def test_rag_search_hybrid_user_scoped() -> None:
    db = InMemoryDatabase()
    registry = build_default_registry()

    await db.insert("documents", "user-a", {"id": "doc-a", "filename": "handbook.pdf"})
    await db.insert("documents", "user-b", {"id": "doc-b", "filename": "secret.pdf"})

    text_a = "AgentForge hybrid retrieval combines vector similarity and keyword search."
    text_b = "AgentForge private secret blueprint for user B."
    await db.insert(
        "chunks",
        "user-a",
        {
            "id": "chunk-a1",
            "document_id": "doc-a",
            "chunk_index": 0,
            "page_number": 2,
            "content": text_a,
            "embedding": _deterministic_embedding(text_a),
        },
    )
    await db.insert(
        "chunks",
        "user-b",
        {
            "id": "chunk-b1",
            "document_id": "doc-b",
            "chunk_index": 0,
            "page_number": 1,
            "content": text_b,
            "embedding": _deterministic_embedding(text_b),
        },
    )

    result = await registry.execute(
        "rag_search",
        {"query": "hybrid retrieval keyword search", "top_k": 5},
        user_id="user-a",
        db=db,
    )
    assert result.error is None
    hits = result.output["results"]
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "chunk-a1"
    assert hits[0]["filename"] == "handbook.pdf"
    assert hits[0]["page_number"] == 2


@pytest.mark.asyncio
async def test_web_search_handles_success_rate_limit_and_offline() -> None:
    db = InMemoryDatabase()
    registry = build_default_registry()

    # Successful DDG instant answer response.
    ok_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "Heading": "FastAPI",
                "AbstractText": "FastAPI is a modern Python web framework.",
                "AbstractURL": "https://fastapi.tiangolo.com/",
                "RelatedTopics": [
                    {"Text": "Starlette - Lightweight ASGI framework", "FirstURL": "https://www.starlette.io/"}
                ],
            },
        )
    )
    async with httpx.AsyncClient(transport=ok_transport) as client:
        ok_rec = await registry.execute(
            "web_search",
            {"query": "FastAPI\x00 framework", "max_results": 3},
            user_id="user-a",
            db=db,
            http_client=client,
        )
    assert ok_rec.error is None
    assert ok_rec.output["status"] == "ok"
    assert len(ok_rec.output["results"]) == 2
    assert "\x00" not in ok_rec.output["query"]

    # Rate limit response (429).
    rl_transport = httpx.MockTransport(lambda req: httpx.Response(429, text="Too Many Requests"))
    async with httpx.AsyncClient(transport=rl_transport) as client:
        rl_rec = await registry.execute(
            "web_search",
            {"query": "FastAPI"},
            user_id="user-a",
            db=db,
            http_client=client,
        )
    assert rl_rec.error is None
    assert rl_rec.output["status"] == "rate_limited"

    # Offline / network error.
    def fail_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Network unreachable", request=req)

    offline_transport = httpx.MockTransport(fail_handler)
    async with httpx.AsyncClient(transport=offline_transport) as client:
        off_rec = await registry.execute(
            "web_search",
            {"query": "FastAPI"},
            user_id="user-a",
            db=db,
            http_client=client,
        )
    assert off_rec.error is None
    assert off_rec.output["status"] == "unavailable"
    assert json.loads(json.dumps(off_rec.output))["results"] == []
