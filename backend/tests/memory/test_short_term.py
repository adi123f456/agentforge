"""Tests for sliding-window short-term conversation memory and auto-summarization."""

from __future__ import annotations

import pytest

from app.core.database import InMemoryDatabase
from app.core.schemas import ConversationMessage, MemoryQueryRequest, MemoryType, ModelTier
from app.memory.long_term import LongTermMemoryManager
from app.memory.short_term import ShortTermMemoryManager, estimate_tokens, trim_window


def test_trim_window_respects_max_messages_and_preserves_system() -> None:
    msgs = [
        ConversationMessage(role="system", content="You are concise."),
        ConversationMessage(role="user", content="turn 1"),
        ConversationMessage(role="assistant", content="reply 1"),
        ConversationMessage(role="user", content="turn 2"),
        ConversationMessage(role="assistant", content="reply 2"),
    ]
    kept, evicted = trim_window(msgs, max_messages=3, max_tokens=500)

    assert [m.content for m in kept] == ["You are concise.", "turn 2", "reply 2"]
    assert [m.content for m in evicted] == ["turn 1", "reply 1"]


def test_trim_window_respects_token_budget() -> None:
    msgs = [
        ConversationMessage(role="user", content="a" * 80),  # ~24 tokens
        ConversationMessage(role="assistant", content="b" * 80),  # ~24 tokens
        ConversationMessage(role="user", content="c" * 40),  # ~14 tokens
    ]
    kept, evicted = trim_window(msgs, max_messages=10, max_tokens=40)

    assert [m.content for m in kept] == ["b" * 80, "c" * 40]
    assert [m.content for m in evicted] == ["a" * 80]


def test_estimate_tokens_handles_empty() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") >= 1


@pytest.mark.asyncio
async def test_short_term_window_overflow_triggers_summary_and_isolation() -> None:
    db = InMemoryDatabase()
    long_term = LongTermMemoryManager(db=db)
    manager = ShortTermMemoryManager(db=db, long_term=long_term, max_messages=3, max_tokens=500)

    convo = await manager.create_conversation(
        "user-a",
        title="Roadmap chat",
        model_tier=ModelTier.MID,
    )
    assert convo.user_id == "user-a"

    _, s1 = await manager.append_message("user-a", convo.id, "user", "We chose Postgres pgvector.")
    _, s2 = await manager.append_message("user-a", convo.id, "assistant", "Great choice for hybrid RAG.")
    _, s3 = await manager.append_message("user-a", convo.id, "user", "Keep latency under 200ms.")
    assert s1 is None and s2 is None and s3 is None

    # 4th message overflows max_messages=3 -> triggers automatic summary creation
    updated, summary_item = await manager.append_message(
        "user-a",
        convo.id,
        "assistant",
        "I will optimize indexes for low latency.",
    )
    assert len(updated.messages) == 3
    assert summary_item is not None
    assert summary_item.memory_type == MemoryType.SUMMARY
    assert summary_item.conversation_id == convo.id
    assert "Postgres pgvector" in summary_item.content
    assert updated.metadata["evicted_count"] == 1
    assert "Postgres pgvector" in updated.metadata["rolling_summary"]

    # Context window includes rolling summary system message + active window
    ctx = manager.build_context_window(updated)
    assert len(ctx) == 4
    assert ctx[0].role == "system"
    assert "Postgres pgvector" in ctx[0].content

    # Stored summary is searchable via long-term memory strictly for user-a
    recalled_a = await long_term.recall(
        "user-a",
        MemoryQueryRequest(query="pgvector choice", memory_type=MemoryType.SUMMARY),
    )
    assert len(recalled_a.items) == 1

    recalled_b = await long_term.recall(
        "user-b",
        MemoryQueryRequest(query="pgvector choice", memory_type=MemoryType.SUMMARY),
    )
    assert recalled_b.items == []

    # Cross-user conversation isolation
    assert await manager.get_conversation("user-b", convo.id) is None
    assert await manager.delete_conversation("user-b", convo.id) is False
    assert (await manager.list_conversations("user-b")).total == 0
    assert await manager.delete_conversation("user-a", convo.id) is True
    assert await manager.get_conversation("user-a", convo.id) is None
