"""Long-term semantic and summary memory service with strict per-user isolation.

Persists short-term, long-term, and conversation-summary memories into the
`memories` table via `DatabaseBackend`. Retrieval combines deterministic
384-dim cosine similarity with a configurable recency boost and importance
weight so recent, high-importance memories rank naturally alongside strong
semantic matches. Every operation validates ownership by `user_id` both at the
database query boundary and defensively on returned records.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any

from app.core.database import DatabaseBackend, get_db
from app.core.schemas import (
    ConversationMessage,
    MemoryCreateRequest,
    MemoryItem,
    MemoryQueryRequest,
    MemoryQueryResponse,
    MemoryType,
    ModelTier,
    PaginatedResponse,
    utc_now,
)
from app.llm.base import LLMClient, ProviderError, get_llm_client
from app.memory.embeddings import cosine_similarity, embed_text

logger = logging.getLogger(__name__)

_TABLE = "memories"
_DEFAULT_HALF_LIFE_DAYS = 14.0
_SIMILARITY_WEIGHT = 0.78
_RECENCY_WEIGHT = 0.14
_IMPORTANCE_WEIGHT = 0.08


def _parse_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value:
        try:
            normalized = value.replace("Z", "+00:00")
            parsed = datetime.fromisoformat(normalized)
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return utc_now()


def _row_to_memory(row: dict[str, Any], *, similarity: float | None = None) -> MemoryItem:
    raw_type = row.get("memory_type", MemoryType.LONG.value)
    memory_type = raw_type if isinstance(raw_type, MemoryType) else MemoryType(str(raw_type))
    return MemoryItem(
        id=str(row["id"]),
        user_id=str(row["user_id"]),
        conversation_id=row.get("conversation_id"),
        memory_type=memory_type,
        content=str(row.get("content") or ""),
        importance=float(row.get("importance") if row.get("importance") is not None else 0.5),
        similarity=round(similarity, 6) if similarity is not None else None,
        metadata=dict(row.get("metadata") or {}),
        created_at=_parse_datetime(row.get("created_at")),
        updated_at=_parse_datetime(row.get("updated_at")),
    )


def compute_recency_boost(
    created_at: datetime,
    *,
    now: datetime | None = None,
    half_life_days: float = _DEFAULT_HALF_LIFE_DAYS,
) -> float:
    """Compute an exponential recency score in `(0.0, 1.0]`."""
    reference = now or utc_now()
    ts = created_at if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
    age_seconds = max(0.0, (reference - ts).total_seconds())
    age_days = age_seconds / 86_400.0
    if half_life_days <= 0:
        return 1.0
    return math.exp(-math.log(2.0) * (age_days / half_life_days))


def _extractive_summary(
    messages: list[ConversationMessage],
    existing_summary: str | None = None,
    max_chars: int = 1200,
) -> str:
    """Build a concise deterministic summary without calling an external LLM."""
    parts: list[str] = []
    if existing_summary and existing_summary.strip():
        parts.append(f"Previous context: {existing_summary.strip()}")

    for msg in messages:
        text = " ".join(msg.content.strip().split())
        if not text:
            continue
        snippet = text if len(text) <= 220 else f"{text[:217]}..."
        parts.append(f"{msg.role.capitalize()}: {snippet}")

    summary = "\n".join(parts).strip()
    if not summary:
        return "Empty conversation segment."
    if len(summary) <= max_chars:
        return summary
    return f"{summary[: max_chars - 3]}..."


class LongTermMemoryManager:
    """Service layer for storing, recalling, summarizing, and forgetting memories."""

    def __init__(
        self,
        db: DatabaseBackend | None = None,
        llm_client: LLMClient | None = None,
        *,
        half_life_days: float = _DEFAULT_HALF_LIFE_DAYS,
        similarity_weight: float = _SIMILARITY_WEIGHT,
        recency_weight: float = _RECENCY_WEIGHT,
        importance_weight: float = _IMPORTANCE_WEIGHT,
    ) -> None:
        self._db = db
        self._llm_client = llm_client
        self._half_life_days = half_life_days
        self._similarity_weight = similarity_weight
        self._recency_weight = recency_weight
        self._importance_weight = importance_weight

    @property
    def db(self) -> DatabaseBackend:
        return self._db if self._db is not None else get_db()

    @property
    def llm(self) -> LLMClient:
        return self._llm_client if self._llm_client is not None else get_llm_client()

    async def remember(self, user_id: str, request: MemoryCreateRequest) -> MemoryItem:
        """Persist a new semantic memory with its deterministic 384-dim embedding."""
        cleaned_content = request.content.strip()
        if not cleaned_content:
            raise ValueError("Memory content cannot be empty.")

        embedding = embed_text(cleaned_content)
        payload: dict[str, Any] = {
            "conversation_id": request.conversation_id,
            "memory_type": request.memory_type.value,
            "content": cleaned_content,
            "embedding": embedding,
            "importance": request.importance,
            "metadata": dict(request.metadata or {}),
        }
        stored = await self.db.insert(_TABLE, user_id, payload)
        return _row_to_memory(stored)

    async def get_memory(self, user_id: str, memory_id: str) -> MemoryItem | None:
        """Fetch a single memory owned by `user_id`, returning None otherwise."""
        row = await self.db.get(_TABLE, user_id, memory_id)
        if row is None or str(row.get("user_id")) != str(user_id):
            return None
        return _row_to_memory(row)

    async def list_memories(
        self,
        user_id: str,
        *,
        memory_type: MemoryType | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> PaginatedResponse[MemoryItem]:
        """List memories owned by `user_id` with optional type filtering."""
        filters = {"memory_type": memory_type.value} if memory_type is not None else None
        all_rows = await self.db.list(
            _TABLE,
            user_id,
            filters=filters,
            limit=max(limit + offset + 50, 200),
            offset=0,
            order_by="created_at",
            descending=True,
        )
        owned_rows = [r for r in all_rows if str(r.get("user_id")) == str(user_id)]
        total = len(owned_rows)
        sliced = owned_rows[offset : offset + limit]
        return PaginatedResponse[MemoryItem](
            items=[_row_to_memory(r) for r in sliced],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def recall(
        self,
        user_id: str,
        request: MemoryQueryRequest,
        *,
        now: datetime | None = None,
    ) -> MemoryQueryResponse:
        """Search user memories by cosine similarity blended with recency and importance."""
        query_text = request.query.strip()
        if not query_text:
            return MemoryQueryResponse(query=request.query, items=[])

        query_embedding = embed_text(query_text)
        filters = (
            {"memory_type": request.memory_type.value}
            if request.memory_type is not None
            else None
        )
        candidate_k = max(request.top_k * 4, 20)
        rows = await self.db.vector_search(
            _TABLE,
            user_id,
            query_embedding,
            top_k=candidate_k,
            filters=filters,
            embedding_field="embedding",
        )

        ref_now = now or utc_now()
        ranked: list[tuple[float, MemoryItem]] = []
        for row in rows:
            # Defense-in-depth check ensuring cross-user isolation.
            if str(row.get("user_id")) != str(user_id):
                continue

            raw_score = row.get("score")
            if raw_score is None:
                row_emb = row.get("embedding")
                if isinstance(row_emb, list) and row_emb:
                    raw_score = cosine_similarity(query_embedding, row_emb)
                else:
                    raw_score = 0.0

            # Normalize cosine similarity from [-1, 1] into [0, 1] for blending.
            normalized_sim = max(0.0, min(1.0, (float(raw_score) + 1.0) / 2.0)) if float(raw_score) < 0 else max(0.0, min(1.0, float(raw_score)))
            created_at = _parse_datetime(row.get("created_at"))
            recency = compute_recency_boost(
                created_at,
                now=ref_now,
                half_life_days=self._half_life_days,
            )
            importance = max(0.0, min(1.0, float(row.get("importance") if row.get("importance") is not None else 0.5)))

            blended = (
                self._similarity_weight * normalized_sim
                + self._recency_weight * recency
                + self._importance_weight * importance
            )
            blended = max(0.0, min(1.0, blended))

            item = _row_to_memory(row, similarity=blended)
            item.metadata = {
                **item.metadata,
                "raw_cosine": round(float(raw_score), 6),
                "recency_boost": round(recency, 6),
            }
            ranked.append((blended, item))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return MemoryQueryResponse(
            query=request.query,
            items=[item for _, item in ranked[: request.top_k]],
        )

    async def summarize_conversation(
        self,
        user_id: str,
        conversation_id: str | None,
        messages: list[ConversationMessage],
        *,
        existing_summary: str | None = None,
        tier: ModelTier = ModelTier.SMALL,
    ) -> MemoryItem:
        """Summarize evicted or full conversation turns and store as a summary memory.

        Uses the configured LLM tier when credentials are available; falls back
        gracefully to a deterministic extractive summary offline or on provider
        errors so memory compaction never crashes a live chat flow.
        """
        summary_text = ""
        summarizer_mode = "extractive"

        status_map = self.llm.configured_status()
        has_configured_provider = any(status_map.values())
        if has_configured_provider and messages:
            transcript_lines = [
                f"{msg.role.upper()}: {msg.content.strip()}"
                for msg in messages
                if msg.content.strip()
            ]
            prompt_parts = []
            if existing_summary:
                prompt_parts.append(f"Existing rolling summary:\n{existing_summary.strip()}")
            prompt_parts.append("New messages to fold into the summary:\n" + "\n".join(transcript_lines))
            prompt = "\n\n".join(prompt_parts)
            try:
                response = await self.llm.chat(
                    prompt,
                    tier=tier,
                    system=(
                        "Compress the conversation history into a concise factual summary "
                        "preserving user goals, preferences, key decisions, and open tasks. "
                        "Write 3-6 crisp sentences with no preamble."
                    ),
                    temperature=0.1,
                    max_tokens=300,
                )
                candidate = response.content.strip()
                if candidate:
                    summary_text = candidate
                    summarizer_mode = f"llm:{response.provider}"
            except ProviderError as exc:
                logger.warning("LLM summarization failed; using extractive fallback: %s", exc)

        if not summary_text:
            summary_text = _extractive_summary(messages, existing_summary=existing_summary)

        request = MemoryCreateRequest(
            content=summary_text,
            memory_type=MemoryType.SUMMARY,
            conversation_id=conversation_id,
            importance=0.75,
            metadata={
                "source": "conversation_compaction",
                "summarizer": summarizer_mode,
                "message_count": len(messages),
            },
        )
        return await self.remember(user_id, request)

    async def forget(self, user_id: str, memory_id: str) -> bool:
        """Delete a memory owned strictly by `user_id`."""
        existing = await self.db.get(_TABLE, user_id, memory_id)
        if existing is None or str(existing.get("user_id")) != str(user_id):
            return False
        return await self.db.delete(_TABLE, user_id, memory_id)
