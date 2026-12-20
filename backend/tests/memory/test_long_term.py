"""Tests for long-term vector memory, recency boost, summarization, and isolation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.core.database import InMemoryDatabase
from app.core.schemas import (
    ConversationMessage,
    LLMRequest,
    LLMResponse,
    MemoryCreateRequest,
    MemoryQueryRequest,
    MemoryType,
    ModelTier,
)
from app.llm.base import LLMClient, LLMProvider, ProviderError
from app.memory.long_term import LongTermMemoryManager, compute_recency_boost


class _FakeProvider(LLMProvider):
    provider_name = "fake"
    tier = ModelTier.SMALL
    default_model = "fake-small"

    def __init__(self, *, configured: bool = True, reply: str = "", fail: bool = False) -> None:
        self._configured = configured
        self._reply = reply
        self._fail = fail

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if self._fail:
            raise ProviderError("boom", provider="fake", retryable=True)
        return LLMResponse(
            content=self._reply,
            tier=self.tier,
            provider=self.provider_name,
            model=self.default_model,
        )


@pytest.mark.asyncio
async def test_remember_recall_forget_and_cross_user_isolation() -> None:
    db = InMemoryDatabase()
    manager = LongTermMemoryManager(db=db)

    mem_python = await manager.remember(
        "user-1",
        MemoryCreateRequest(
            content="User prefers Python FastAPI with strict Pydantic v2 contracts.",
            memory_type=MemoryType.LONG,
            importance=0.9,
        ),
    )
    mem_coffee = await manager.remember(
        "user-1",
        MemoryCreateRequest(
            content="Favorite morning drink is pour-over Ethiopian coffee.",
            memory_type=MemoryType.SHORT,
            importance=0.3,
        ),
    )
    mem_other_user = await manager.remember(
        "user-2",
        MemoryCreateRequest(
            content="Secret Python FastAPI deployment token notes for user two.",
            memory_type=MemoryType.LONG,
            importance=1.0,
        ),
    )

    # Vector recall ranks matching content first and excludes user-2 entirely
    res = await manager.recall(
        "user-1",
        MemoryQueryRequest(query="FastAPI Pydantic backend preferences", top_k=5),
    )
    assert [item.id for item in res.items] == [mem_python.id, mem_coffee.id]
    assert all(item.user_id == "user-1" for item in res.items)
    assert res.items[0].similarity is not None
    assert res.items[0].similarity > (res.items[1].similarity or 0.0)

    # Type filter narrows results
    filtered = await manager.recall(
        "user-1",
        MemoryQueryRequest(query="coffee FastAPI", memory_type=MemoryType.SHORT),
    )
    assert [item.id for item in filtered.items] == [mem_coffee.id]

    # User-1 cannot read or delete user-2's memory
    assert await manager.get_memory("user-1", mem_other_user.id) is None
    assert await manager.forget("user-1", mem_other_user.id) is False
    assert await manager.get_memory("user-2", mem_other_user.id) is not None

    # Forget removes user-1's own memory
    assert await manager.forget("user-1", mem_coffee.id) is True
    assert await manager.get_memory("user-1", mem_coffee.id) is None


@pytest.mark.asyncio
async def test_recall_applies_recency_boost() -> None:
    db = InMemoryDatabase()
    manager = LongTermMemoryManager(db=db, half_life_days=7.0)
    now = datetime.now(timezone.utc)

    old_mem = await manager.remember(
        "user-1",
        MemoryCreateRequest(content="Production release checklist uses canary rollout", importance=0.5),
    )
    new_mem = await manager.remember(
        "user-1",
        MemoryCreateRequest(content="Production release checklist uses canary rollout", importance=0.5),
    )

    # Backdate old_mem directly in the in-memory store to verify decay weighting
    db._tables["memories"][old_mem.id]["created_at"] = (now - timedelta(days=30)).isoformat()
    db._tables["memories"][new_mem.id]["created_at"] = now.isoformat()

    res = await manager.recall(
        "user-1",
        MemoryQueryRequest(query="canary rollout checklist", top_k=2),
        now=now,
    )
    assert res.items[0].id == new_mem.id
    assert res.items[1].id == old_mem.id
    assert (res.items[0].similarity or 0.0) > (res.items[1].similarity or 0.0)
    assert compute_recency_boost(now - timedelta(days=7), now=now, half_life_days=7.0) == pytest.approx(0.5, abs=1e-3)


@pytest.mark.asyncio
async def test_summarize_conversation_llm_and_fallback() -> None:
    db = InMemoryDatabase()
    messages = [
        ConversationMessage(role="user", content="Build a HITL approval queue."),
        ConversationMessage(role="assistant", content="I will add approve, reject, and edit actions."),
    ]

    llm_ok = LLMClient({ModelTier.SMALL: _FakeProvider(reply="User requested HITL approval queue with approve/reject/edit.")})
    manager_llm = LongTermMemoryManager(db=db, llm_client=llm_ok)
    summary_llm = await manager_llm.summarize_conversation("user-1", "conv-1", messages)
    assert summary_llm.memory_type == MemoryType.SUMMARY
    assert summary_llm.metadata["summarizer"] == "llm:fake"
    assert "HITL approval queue" in summary_llm.content

    llm_fail = LLMClient({ModelTier.SMALL: _FakeProvider(fail=True)})
    manager_fallback = LongTermMemoryManager(db=db, llm_client=llm_fail)
    summary_fb = await manager_fallback.summarize_conversation("user-1", "conv-1", messages)
    assert summary_fb.metadata["summarizer"] == "extractive"
    assert "approve, reject, and edit" in summary_fb.content
