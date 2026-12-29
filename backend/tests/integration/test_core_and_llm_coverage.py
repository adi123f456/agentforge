"""Targeted integration tests lifting `app.core` and `app.llm` coverage well above 70%.

Exercises HS256 JWT validation errors, Supabase Auth REST introspection (mocked
httpx), `SupabaseDatabase` CRUD + vector/keyword/hybrid search + error mapping
(mocked httpx), `InMemoryDatabase` edge cases, and `LLMClient` fallback &
provider timeout/network/empty-choice error paths.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel

from app.core.auth import get_current_user, verify_hs256_jwt
from app.core.config import Settings, get_settings
from app.core.database import (
    DatabaseError,
    DuplicateRecordError,
    InMemoryDatabase,
    SupabaseDatabase,
    _cosine_similarity,
    _keyword_score,
    _matches_filters,
    _serialize_value,
    get_db,
    reset_db,
)
from app.core.schemas import LLMMessage, LLMRequest, LLMResponse, ModelTier, TokenUsage
from app.llm.base import LLMClient, LLMProvider, ProviderError
from app.llm.providers import AnthropicProvider, GroqProvider
from app.llm.structured import generate_structured, strip_code_fences


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _sign_jwt(header: dict[str, Any], payload: dict[str, Any], secret: str) -> str:
    h = _b64url(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p = _b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(secret.encode("utf-8"), f"{h}.{p}".encode("ascii"), hashlib.sha256).digest()
    return f"{h}.{p}.{_b64url(sig)}"


# ============================================================================
# app.core.auth & app.core.config
# ============================================================================


class TestAuthAndConfigPaths:
    def test_verify_hs256_jwt_valid_and_error_cases(self) -> None:
        secret = "test-secret"
        valid = _sign_jwt(
            {"alg": "HS256", "typ": "JWT"},
            {"sub": "u-1", "email": "a@b.com", "exp": time.time() + 300},
            secret,
        )
        assert verify_hs256_jwt(valid, secret)["sub"] == "u-1"

        with pytest.raises(ValueError, match="Malformed"):
            verify_hs256_jwt("not.a.valid.jwt", secret)

        with pytest.raises(ValueError, match="decode"):
            verify_hs256_jwt("!!!.@@@.###", secret)

        bad_alg = _sign_jwt({"alg": "RS256"}, {"sub": "u-1"}, secret)
        with pytest.raises(ValueError, match="Unsupported JWT algorithm"):
            verify_hs256_jwt(bad_alg, secret)

        with pytest.raises(ValueError, match="Invalid JWT signature"):
            verify_hs256_jwt(valid, "wrong-secret")

        expired = _sign_jwt({"alg": "HS256"}, {"sub": "u-1", "exp": time.time() - 10}, secret)
        with pytest.raises(ValueError, match="expired"):
            verify_hs256_jwt(expired, secret)

        missing_sub = _sign_jwt({"alg": "HS256"}, {"email": "a@b.com"}, secret)
        with pytest.raises(ValueError, match="missing subject"):
            verify_hs256_jwt(missing_sub, secret)

    @pytest.mark.asyncio
    async def test_get_current_user_modes_and_supabase_rest_introspection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. Invalid HS256 token -> 401 invalid_token
        hs_settings = Settings(APP_ENV="test", SUPABASE_JWT_SECRET="s1")
        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials="bad.jwt.tok"),
                settings=hs_settings,
            )
        assert exc_info.value.status_code == 401

        # 2. Unconfigured auth backend -> 401 auth_not_configured
        unconf = Settings(APP_ENV="test", SUPABASE_JWT_SECRET="", SUPABASE_URL="")
        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials="some-token"),
                settings=unconf,
            )
        assert exc_info.value.status_code == 401
        assert exc_info.value.detail["code"] == "auth_not_configured"

        # 3. Supabase Auth REST verification: ok, 401, missing id, network error
        sb_settings = Settings(
            APP_ENV="test",
            SUPABASE_URL="https://example.supabase.co",
            SUPABASE_ANON_KEY="anon-key",
            SUPABASE_JWT_SECRET="",
        )
        assert sb_settings.is_supabase_configured is True

        real_async_client = httpx.AsyncClient

        def _make_mock_client(handler: Any) -> Any:
            def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
                kwargs["transport"] = httpx.MockTransport(handler)
                return real_async_client(*args, **kwargs)

            return _factory

        # Valid user
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            _make_mock_client(
                lambda req: httpx.Response(
                    200,
                    json={
                        "id": "sb-user-1",
                        "email": "sb@example.com",
                        "role": "admin",
                        "user_metadata": {"full_name": "SB Admin"},
                    },
                )
            ),
        )
        user = await get_current_user(
            credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials="live-tok"),
            settings=sb_settings,
        )
        assert user.id == "sb-user-1"
        assert user.role == "admin"
        assert user.display_name == "SB Admin"

        # Non-200
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            _make_mock_client(lambda req: httpx.Response(401, json={"msg": "expired"})),
        )
        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials="expired"),
                settings=sb_settings,
            )
        assert exc_info.value.status_code == 401

        # Missing id
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            _make_mock_client(lambda req: httpx.Response(200, json={"email": "noid@example.com"})),
        )
        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials="noid"),
                settings=sb_settings,
            )
        assert exc_info.value.status_code == 401

        # Network error
        def _raise_conn(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline", request=req)

        monkeypatch.setattr(httpx, "AsyncClient", _make_mock_client(_raise_conn))
        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials="any"),
                settings=sb_settings,
            )
        assert exc_info.value.status_code == 401
        assert exc_info.value.detail["code"] == "auth_unavailable"


# ============================================================================
# app.core.database (InMemory edge cases + SupabaseDatabase via mocked httpx)
# ============================================================================


class TestDatabaseBackends:
    def test_helpers_edge_cases(self) -> None:
        assert _cosine_similarity([], []) == 0.0
        assert _cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
        assert _keyword_score([], "hello") == 0.0
        assert _keyword_score(["hello"], "!!!") == 0.0
        assert _matches_filters({"status": "ok"}, {"status": ["ok", "warn"]}) is True
        assert _matches_filters({"status": "err"}, {"status": ["ok", "warn"]}) is False
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        assert _serialize_value([{"t": now}]) == [{"t": now.isoformat()}]

    @pytest.mark.asyncio
    async def test_in_memory_duplicate_empty_embedding_and_clear(self) -> None:
        db = InMemoryDatabase()
        await db.insert("items", "u1", {"id": "dup-1", "content": "alpha", "embedding": []})
        with pytest.raises(DuplicateRecordError):
            await db.insert("items", "u1", {"id": "dup-1", "content": "beta"})

        assert await db.vector_search("items", "u1", [1.0, 0.0], top_k=5) == []
        assert await db.keyword_search("items", "u1", "!!!", top_k=5) == []
        await db.clear()
        assert await db.list("items", "u1") == []

    @pytest.mark.asyncio
    async def test_supabase_database_crud_search_and_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = Settings(
            APP_ENV="test",
            SUPABASE_URL="https://example.supabase.co",
            SUPABASE_SERVICE_ROLE_KEY="srv-key",
        )
        db = SupabaseDatabase(settings)
        real_async_client = httpx.AsyncClient
        recorded: list[tuple[str, str]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            recorded.append((request.method, request.url.path))
            path = request.url.path
            if request.method == "POST" and path.endswith("/items"):
                body = json.loads(request.content.decode("utf-8"))
                if body.get("id") == "conflict":
                    return httpx.Response(409, json={"code": "23505", "message": "duplicate"})
                if body.get("id") == "boom":
                    return httpx.Response(500, text="server error")
                return httpx.Response(201, json=[{**body, "id": body.get("id", "sb-1")}])
            if request.method == "GET" and path.endswith("/items"):
                return httpx.Response(
                    200,
                    json=[
                        {
                            "id": "sb-1",
                            "user_id": "u1",
                            "content": "hello world",
                            "embedding": [1.0, 0.0],
                        }
                    ],
                )
            if request.method == "PATCH" and path.endswith("/items"):
                return httpx.Response(200, json=[{"id": "sb-1", "content": "updated"}])
            if request.method == "DELETE" and path.endswith("/items"):
                return httpx.Response(200, json=[{"id": "sb-1"}])
            if request.method == "POST" and path.endswith("/rpc/match_memories"):
                return httpx.Response(
                    200,
                    json=[{"id": "m1", "content": "remembered", "similarity": 0.92}],
                )
            if request.method == "POST" and path.endswith("/rpc/match_chunks_hybrid"):
                return httpx.Response(
                    200,
                    json=[{"id": "c1", "content": "chunk hit", "score": 0.88}],
                )
            return httpx.Response(404, text="not found")

        def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            kwargs["transport"] = httpx.MockTransport(_handler)
            return real_async_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", _factory)

        inserted = await db.insert("items", "u1", {"content": "hello world"})
        assert inserted["id"] == "sb-1"

        with pytest.raises(DuplicateRecordError):
            await db.insert("items", "u1", {"id": "conflict"})
        with pytest.raises(DatabaseError):
            await db.insert("items", "u1", {"id": "boom"})

        assert (await db.get("items", "u1", "sb-1"))["id"] == "sb-1"
        listed = await db.list("items", "u1", filters={"status": ["ok", "new"]}, limit=10)
        assert len(listed) == 1
        assert (await db.update("items", "u1", "sb-1", {"content": "updated"}))["content"] == "updated"
        assert await db.delete("items", "u1", "sb-1") is True

        mem_hits = await db.vector_search("memories", "u1", [1.0, 0.0], top_k=3)
        assert mem_hits[0]["score"] == 0.92
        vec_hits = await db.vector_search("items", "u1", [1.0, 0.0], top_k=3)
        assert vec_hits[0]["score"] == 1.0
        kw_hits = await db.keyword_search("items", "u1", "hello", top_k=3, filters={"kind": "doc"})
        assert kw_hits[0]["score"] > 0.0
        hybrid_chunks = await db.hybrid_search(
            "chunks", "u1", "hello", [1.0, 0.0], top_k=3, filters={"document_id": "d1"}
        )
        assert hybrid_chunks[0]["id"] == "c1"
        hybrid_items = await db.hybrid_search("items", "u1", "hello", [1.0, 0.0], top_k=3)
        assert hybrid_items[0]["id"] == "sb-1"
        assert any(path.endswith("/rpc/match_chunks_hybrid") for _, path in recorded)

    def test_get_db_factory_selects_supabase_or_memory(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
        monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "srv-key")
        get_settings.cache_clear()
        reset_db(None)
        try:
            assert isinstance(get_db(), SupabaseDatabase)
        finally:
            reset_db(None)
            get_settings.cache_clear()

        monkeypatch.setenv("SUPABASE_URL", "")
        monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "")
        monkeypatch.setenv("SUPABASE_ANON_KEY", "")
        get_settings.cache_clear()
        try:
            assert isinstance(get_db(), InMemoryDatabase)
        finally:
            reset_db(None)
            get_settings.cache_clear()


# ============================================================================
# app.llm (fallback, retryable vs non-retryable, mocked httpx errors, structured)
# ============================================================================


class _StubProvider(LLMProvider):
    def __init__(
        self,
        name: str,
        tier: ModelTier,
        *,
        configured: bool = True,
        exc: ProviderError | None = None,
        content: str = "ok",
    ) -> None:
        self.provider_name = name
        self.tier = tier
        self.default_model = f"{name}-model"
        self._configured = configured
        self._exc = exc
        self._content = content

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if self._exc is not None:
            raise self._exc
        return LLMResponse(
            content=self._content,
            tier=self.tier,
            provider=self.provider_name,
            model=self.default_model,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


class _SampleOutput(BaseModel):
    answer: int


class TestLLMFallbackAndProviderErrors:
    @pytest.mark.asyncio
    async def test_llm_client_unregistered_and_fallback_branches(self) -> None:
        req = LLMRequest(tier=ModelTier.SMALL, messages=[LLMMessage(role="user", content="hi")])

        empty_client = LLMClient({})
        with pytest.raises(ProviderError, match="No provider registered"):
            empty_client.get_provider(ModelTier.SMALL)

        # Skips unconfigured tiers and falls back on retryable error
        client = LLMClient(
            {
                ModelTier.SMALL: _StubProvider(
                    "groq",
                    ModelTier.SMALL,
                    exc=ProviderError("rate limit", provider="groq", status_code=429, retryable=True),
                ),
                ModelTier.MID: _StubProvider("nim", ModelTier.MID, configured=False),
                ModelTier.LARGE: _StubProvider("anthropic", ModelTier.LARGE, content="fallback-ok"),
            }
        )
        res = await client.generate_with_fallback(req, fallback_tiers=[ModelTier.MID, ModelTier.LARGE])
        assert res.content == "fallback-ok"
        assert res.tier == ModelTier.LARGE

        # Non-retryable error stops fallback immediately
        non_retry = LLMClient(
            {
                ModelTier.SMALL: _StubProvider(
                    "groq",
                    ModelTier.SMALL,
                    exc=ProviderError("bad key", provider="groq", status_code=401, retryable=False),
                ),
                ModelTier.LARGE: _StubProvider("anthropic", ModelTier.LARGE, content="should-not-hit"),
            }
        )
        with pytest.raises(ProviderError, match="bad key"):
            await non_retry.generate_with_fallback(req, fallback_tiers=[ModelTier.LARGE])

        # All retryable errors exhausted -> re-raises last_error
        all_fail = LLMClient(
            {
                ModelTier.SMALL: _StubProvider(
                    "groq",
                    ModelTier.SMALL,
                    exc=ProviderError("timeout", provider="groq", status_code=408, retryable=True),
                ),
            }
        )
        with pytest.raises(ProviderError, match="timeout"):
            await all_fail.generate_with_fallback(req)

        # No configured providers -> raises router ProviderError
        none_conf = LLMClient(
            {ModelTier.SMALL: _StubProvider("groq", ModelTier.SMALL, configured=False)}
        )
        with pytest.raises(ProviderError, match="No configured provider"):
            await none_conf.generate_with_fallback(req)

    @pytest.mark.asyncio
    async def test_provider_json_mode_empty_choices_timeout_and_network_errors(self) -> None:
        req = LLMRequest(
            tier=ModelTier.SMALL,
            messages=[LLMMessage(role="user", content="return json")],
            json_mode=True,
        )
        cfg = Settings(GROQ_API_KEY="g-key", ANTHROPIC_API_KEY="a-key")

        # Empty choices on Groq
        groq_empty = GroqProvider(
            cfg,
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": []})),
        )
        with pytest.raises(ProviderError, match="empty choices"):
            await groq_empty.generate(req)

        # Network error on Groq
        def _net_err(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("dns fail", request=request)

        groq_net = GroqProvider(cfg, transport=httpx.MockTransport(_net_err))
        with pytest.raises(ProviderError, match="network error"):
            await groq_net.generate(req)

        # Unconfigured Anthropic
        anth_unconf = AnthropicProvider(Settings(ANTHROPIC_API_KEY=""))
        with pytest.raises(ProviderError, match="not configured"):
            await anth_unconf.generate(req)

        # Anthropic system-only message + timeout + network error
        sys_only = LLMRequest(
            tier=ModelTier.LARGE,
            messages=[LLMMessage(role="system", content="system only")],
        )
        anth_ok = AnthropicProvider(
            cfg,
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    200,
                    json={
                        "id": "msg_1",
                        "model": "claude-3-5-sonnet-latest",
                        "content": [{"type": "text", "text": "hello"}],
                        "usage": {"input_tokens": 5, "output_tokens": 3},
                    },
                )
            ),
        )
        out = await anth_ok.generate(sys_only)
        assert out.content == "hello"

        def _timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        anth_timeout = AnthropicProvider(cfg, transport=httpx.MockTransport(_timeout))
        with pytest.raises(ProviderError, match="timed out"):
            await anth_timeout.generate(sys_only)

        anth_net = AnthropicProvider(cfg, transport=httpx.MockTransport(_net_err))
        with pytest.raises(ProviderError, match="network error"):
            await anth_net.generate(sys_only)

    @pytest.mark.asyncio
    async def test_structured_output_array_extraction_and_retry(self) -> None:
        assert strip_code_fences('Here is data: [1, 2, 3] thanks!') == "[1, 2, 3]"

        client = LLMClient(
            {ModelTier.SMALL: _StubProvider("groq", ModelTier.SMALL, content="not-json")}
        )
        with pytest.raises(RuntimeError):
            await generate_structured(
                client,
                response_model=_SampleOutput,
                messages=[LLMMessage(role="user", content="give answer")],
                max_retries=0,
            )
