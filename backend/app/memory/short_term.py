"""Sliding-window short-term conversation memory with automatic compaction.

Manages persistent multi-turn threads in the `conversations` table scoped strictly
by `user_id`. Enforces both `max_messages` and `max_tokens` budgets on the live
window; when older turns overflow, they are automatically summarized via
`LongTermMemoryManager.summarize_conversation` and folded into the thread's
`metadata["rolling_summary"]` so long conversations remain bounded in tokens
without losing critical context.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Literal

from app.core.database import DatabaseBackend, get_db
from app.core.schemas import (
    ConversationMessage,
    ConversationRecord,
    LLMMessage,
    MemoryItem,
    ModelTier,
    PaginatedResponse,
    ToolCallRecord,
    utc_now,
)
from app.memory.long_term import LongTermMemoryManager

_TABLE = "conversations"
_MESSAGE_OVERHEAD_TOKENS = 4


def _parse_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return utc_now()


def _row_to_conversation(row: dict[str, Any]) -> ConversationRecord:
    raw_messages = row.get("messages") or []
    messages = [
        msg if isinstance(msg, ConversationMessage) else ConversationMessage.model_validate(msg)
        for msg in raw_messages
    ]
    raw_tier = row.get("model_tier", ModelTier.SMALL.value)
    tier = raw_tier if isinstance(raw_tier, ModelTier) else ModelTier(str(raw_tier))
    return ConversationRecord(
        id=str(row["id"]),
        user_id=str(row["user_id"]),
        title=str(row.get("title") or "New Conversation"),
        messages=messages,
        model_tier=tier,
        metadata=dict(row.get("metadata") or {}),
        created_at=_parse_datetime(row.get("created_at")),
        updated_at=_parse_datetime(row.get("updated_at")),
    )


def estimate_tokens(text: str) -> int:
    """Estimate token count using a lightweight 4-chars-per-token heuristic."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4.0))


def estimate_message_tokens(message: ConversationMessage) -> int:
    """Estimate total token footprint of a single `ConversationMessage`."""
    return _MESSAGE_OVERHEAD_TOKENS + estimate_tokens(message.content)


def trim_window(
    messages: list[ConversationMessage],
    *,
    max_messages: int,
    max_tokens: int,
) -> tuple[list[ConversationMessage], list[ConversationMessage]]:
    """Partition `messages` into `(kept_window, evicted_messages)`.

    Preserves the newest turns within both `max_messages` and `max_tokens`.
    System messages at the head of the conversation are preserved when possible
    so instructions stay anchored in context.
    """
    if max_messages < 1:
        raise ValueError("max_messages must be at least 1.")
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1.")

    if not messages:
        return [], []

    leading_system: list[ConversationMessage] = []
    idx = 0
    while idx < len(messages) and messages[idx].role == "system":
        leading_system.append(messages[idx])
        idx += 1
    body = messages[idx:]

    # Reserve budget for leading system messages first when they fit.
    system_kept: list[ConversationMessage] = []
    system_evicted: list[ConversationMessage] = []
    used_tokens = 0
    for sys_msg in leading_system:
        msg_tokens = estimate_message_tokens(sys_msg)
        if len(system_kept) < max_messages and (used_tokens + msg_tokens <= max_tokens):
            system_kept.append(sys_msg)
            used_tokens += msg_tokens
        else:
            system_evicted.append(sys_msg)

    available_slots = max(0, max_messages - len(system_kept))
    body_kept_rev: list[ConversationMessage] = []
    body_evicted_rev: list[ConversationMessage] = []

    for msg in reversed(body):
        msg_tokens = estimate_message_tokens(msg)
        can_fit_count = len(body_kept_rev) < available_slots
        can_fit_tokens = used_tokens + msg_tokens <= max_tokens

        # Always keep at least the newest single turn if body_kept is empty so
        # callers never lose the prompt that triggered compaction.
        if not body_kept_rev and available_slots >= 1 and not body_evicted_rev:
            body_kept_rev.append(msg)
            used_tokens += msg_tokens
        elif can_fit_count and can_fit_tokens and not body_evicted_rev:
            body_kept_rev.append(msg)
            used_tokens += msg_tokens
        else:
            body_evicted_rev.append(msg)

    kept = system_kept + list(reversed(body_kept_rev))
    evicted = system_evicted + list(reversed(body_evicted_rev))
    return kept, evicted


class ShortTermMemoryManager:
    """Sliding-window conversation manager with automatic long-term summarization."""

    def __init__(
        self,
        db: DatabaseBackend | None = None,
        long_term: LongTermMemoryManager | None = None,
        *,
        max_messages: int = 20,
        max_tokens: int = 2048,
    ) -> None:
        self._db = db
        self._long_term = long_term
        self.max_messages = max_messages
        self.max_tokens = max_tokens

    @property
    def db(self) -> DatabaseBackend:
        return self._db if self._db is not None else get_db()

    @property
    def long_term(self) -> LongTermMemoryManager:
        return (
            self._long_term
            if self._long_term is not None
            else LongTermMemoryManager(db=self.db)
        )

    async def create_conversation(
        self,
        user_id: str,
        *,
        title: str = "New Conversation",
        model_tier: ModelTier = ModelTier.SMALL,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationRecord:
        """Create and persist a new conversation owned by `user_id`."""
        record = ConversationRecord(
            user_id=user_id,
            title=title.strip() or "New Conversation",
            model_tier=model_tier,
            metadata=dict(metadata or {}),
        )
        stored = await self.db.insert(
            _TABLE,
            user_id,
            record.model_dump(mode="json"),
        )
        return _row_to_conversation(stored)

    async def get_conversation(
        self,
        user_id: str,
        conversation_id: str,
    ) -> ConversationRecord | None:
        """Fetch a conversation strictly owned by `user_id`."""
        row = await self.db.get(_TABLE, user_id, conversation_id)
        if row is None or str(row.get("user_id")) != str(user_id):
            return None
        return _row_to_conversation(row)

    async def list_conversations(
        self,
        user_id: str,
        *,
        limit: int = 20,
        offset: int = 0,
    ) -> PaginatedResponse[ConversationRecord]:
        """List conversations owned by `user_id`, ordered by most recently updated."""
        rows = await self.db.list(
            _TABLE,
            user_id,
            limit=max(limit + offset + 50, 200),
            offset=0,
            order_by="updated_at",
            descending=True,
        )
        owned = [r for r in rows if str(r.get("user_id")) == str(user_id)]
        total = len(owned)
        sliced = owned[offset : offset + limit]
        return PaginatedResponse[ConversationRecord](
            items=[_row_to_conversation(r) for r in sliced],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        """Delete a conversation strictly owned by `user_id`."""
        existing = await self.db.get(_TABLE, user_id, conversation_id)
        if existing is None or str(existing.get("user_id")) != str(user_id):
            return False
        return await self.db.delete(_TABLE, user_id, conversation_id)

    async def append_message(
        self,
        user_id: str,
        conversation_id: str,
        role: Literal["system", "user", "assistant", "tool"],
        content: str,
        *,
        tool_calls: list[ToolCallRecord] | None = None,
        auto_summarize: bool = True,
    ) -> tuple[ConversationRecord, MemoryItem | None]:
        """Append a message, trim overflowing turns, and optionally auto-summarize.

        Returns `(updated_conversation, summary_memory_item)` where
        `summary_memory_item` is populated only when the window overflowed and
        `auto_summarize=True`.
        """
        conversation = await self.get_conversation(user_id, conversation_id)
        if conversation is None:
            raise LookupError(f"Conversation {conversation_id!r} not found.")

        new_msg = ConversationMessage(
            role=role,
            content=content,
            tool_calls=list(tool_calls or []),
        )
        combined = [*conversation.messages, new_msg]
        kept, evicted = trim_window(
            combined,
            max_messages=self.max_messages,
            max_tokens=self.max_tokens,
        )

        metadata = dict(conversation.metadata)
        summary_item: MemoryItem | None = None

        if evicted:
            previous_count = int(metadata.get("evicted_count", 0))
            metadata["evicted_count"] = previous_count + len(evicted)
            if auto_summarize:
                existing_summary = metadata.get("rolling_summary")
                summary_item = await self.long_term.summarize_conversation(
                    user_id,
                    conversation_id,
                    evicted,
                    existing_summary=str(existing_summary) if existing_summary else None,
                    tier=conversation.model_tier,
                )
                metadata["rolling_summary"] = summary_item.content
                metadata["last_summary_id"] = summary_item.id
                metadata["last_summarized_at"] = summary_item.created_at.isoformat()

        metadata["window_token_estimate"] = sum(estimate_message_tokens(m) for m in kept)

        updated_row = await self.db.update(
            _TABLE,
            user_id,
            conversation_id,
            {
                "messages": [m.model_dump(mode="json") for m in kept],
                "metadata": metadata,
            },
        )
        if updated_row is None:
            raise LookupError(f"Conversation {conversation_id!r} could not be updated.")
        return _row_to_conversation(updated_row), summary_item

    def build_context_window(self, conversation: ConversationRecord) -> list[LLMMessage]:
        """Convert a conversation's rolling summary and active window into LLM messages."""
        result: list[LLMMessage] = []
        rolling_summary = conversation.metadata.get("rolling_summary")
        if rolling_summary:
            result.append(
                LLMMessage(
                    role="system",
                    content=f"Summary of earlier conversation turns:\n{rolling_summary}",
                )
            )
        for msg in conversation.messages:
            result.append(LLMMessage(role=msg.role, content=msg.content))
        return result
