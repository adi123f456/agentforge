"""Dual-mode async database abstraction for AgentForge.

Exposes a single `DatabaseBackend` interface implemented by:
- `SupabaseDatabase`: Async PostgREST + pgvector RPC client over `httpx`.
- `InMemoryDatabase`: Async-safe in-memory store supporting per-user isolation,
  unique `idempotency_key` checks, cosine similarity vector search, token-based
  keyword search, and Reciprocal Rank Fusion (RRF) hybrid retrieval.

Call `get_db()` to obtain the active singleton backend selected from `Settings`.
"""

from __future__ import annotations

import asyncio
import copy
import math
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import httpx

from app.core.config import Settings, get_settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class DatabaseError(RuntimeError):
    """Base error raised by database backends."""


class DuplicateRecordError(DatabaseError):
    """Raised when a uniqueness constraint (e.g., `idempotency_key`) is violated."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _keyword_score(query_tokens: list[str], content: str) -> float:
    if not query_tokens or not content:
        return 0.0
    doc_tokens = _tokenize(content)
    if not doc_tokens:
        return 0.0
    doc_freq: dict[str, int] = {}
    for tok in doc_tokens:
        doc_freq[tok] = doc_freq.get(tok, 0) + 1
    unique_query = set(query_tokens)
    hits = sum(doc_freq.get(tok, 0) for tok in unique_query)
    if hits == 0:
        return 0.0
    coverage = sum(1 for tok in unique_query if tok in doc_freq) / len(unique_query)
    tf_boost = hits / (hits + 1.5)
    return 0.65 * coverage + 0.35 * tf_boost


def _matches_filters(record: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        actual = record.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _serialize_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, list):
        return [_serialize_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in value.items()}
    return value


class DatabaseBackend(ABC):
    """Abstract async persistence contract enforced across all Stage 1 services."""

    name: str

    @abstractmethod
    async def insert(self, table: str, user_id: str, record: dict[str, Any]) -> dict[str, Any]:
        """Insert a record scoped to `user_id` and return the stored record."""

    @abstractmethod
    async def get(self, table: str, user_id: str, record_id: str) -> dict[str, Any] | None:
        """Fetch a single record owned by `user_id`, or return `None`."""

    @abstractmethod
    async def list(
        self,
        table: str,
        user_id: str,
        filters: dict[str, Any] | None = None,
        limit: int = 100,
        offset: int = 0,
        order_by: str | None = "created_at",
        descending: bool = True,
    ) -> list[dict[str, Any]]:
        """Return filtered records owned by `user_id`."""

    @abstractmethod
    async def update(
        self,
        table: str,
        user_id: str,
        record_id: str,
        patch: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Partially update a record owned by `user_id`, returning `None` if missing."""

    @abstractmethod
    async def delete(self, table: str, user_id: str, record_id: str) -> bool:
        """Delete a record owned by `user_id`, returning True when deleted."""

    @abstractmethod
    async def vector_search(
        self,
        table: str,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        embedding_field: str = "embedding",
    ) -> list[dict[str, Any]]:
        """Search records by cosine similarity against `embedding_field`."""

    @abstractmethod
    async def keyword_search(
        self,
        table: str,
        user_id: str,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        text_field: str = "content",
    ) -> list[dict[str, Any]]:
        """Search records by lexical relevance against `text_field`."""

    async def hybrid_search(
        self,
        table: str,
        user_id: str,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        rrf_k: int = 60,
        embedding_field: str = "embedding",
        text_field: str = "content",
    ) -> list[dict[str, Any]]:
        """Fuse vector and keyword rankings via Reciprocal Rank Fusion (RRF)."""
        fetch_k = max(top_k * 4, 20)
        vec_hits, kw_hits = await asyncio.gather(
            self.vector_search(table, user_id, query_embedding, fetch_k, filters, embedding_field),
            self.keyword_search(table, user_id, query, fetch_k, filters, text_field),
        )

        fused_scores: dict[str, float] = {}
        records: dict[str, dict[str, Any]] = {}

        for rank, item in enumerate(vec_hits, start=1):
            rec_id = str(item["id"])
            fused_scores[rec_id] = fused_scores.get(rec_id, 0.0) + 1.0 / (rrf_k + rank)
            records[rec_id] = item

        for rank, item in enumerate(kw_hits, start=1):
            rec_id = str(item["id"])
            fused_scores[rec_id] = fused_scores.get(rec_id, 0.0) + 1.0 / (rrf_k + rank)
            records.setdefault(rec_id, item)

        ranked = sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for rec_id, score in ranked:
            entry = copy.deepcopy(records[rec_id])
            entry["score"] = round(score, 6)
            results.append(entry)
        return results


class InMemoryDatabase(DatabaseBackend):
    """Thread/async-safe in-memory database mirroring Supabase RLS semantics."""

    name = "memory"

    _UNIQUE_CONSTRAINTS: dict[str, tuple[str, ...]] = {
        "automation_runs": ("idempotency_key",),
    }

    def __init__(self) -> None:
        self._tables: dict[str, dict[str, dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

    def _owner_field(self, table: str) -> str:
        return "id" if table == "users" else "user_id"

    def _is_owned(self, table: str, record: dict[str, Any], user_id: str) -> bool:
        return str(record.get(self._owner_field(table))) == str(user_id)

    async def insert(self, table: str, user_id: str, record: dict[str, Any]) -> dict[str, Any]:
        async with self._lock:
            store = self._tables.setdefault(table, {})
            doc = _serialize_value(copy.deepcopy(record))
            rec_id = str(doc.get("id") or uuid4())
            doc["id"] = rec_id
            owner_field = self._owner_field(table)
            doc[owner_field] = str(user_id)
            now = _now_iso()
            doc.setdefault("created_at", now)
            doc.setdefault("updated_at", now)

            if rec_id in store:
                raise DuplicateRecordError(f"Record {rec_id!r} already exists in {table!r}.")

            for col in self._UNIQUE_CONSTRAINTS.get(table, ()):
                val = doc.get(col)
                if val is not None and any(existing.get(col) == val for existing in store.values()):
                    raise DuplicateRecordError(
                        f"Duplicate value {val!r} for unique column {table}.{col}."
                    )

            store[rec_id] = doc
            return copy.deepcopy(doc)

    async def get(self, table: str, user_id: str, record_id: str) -> dict[str, Any] | None:
        async with self._lock:
            record = self._tables.get(table, {}).get(str(record_id))
            if record is None or not self._is_owned(table, record, user_id):
                return None
            return copy.deepcopy(record)

    async def list(
        self,
        table: str,
        user_id: str,
        filters: dict[str, Any] | None = None,
        limit: int = 100,
        offset: int = 0,
        order_by: str | None = "created_at",
        descending: bool = True,
    ) -> list[dict[str, Any]]:
        async with self._lock:
            rows = [
                rec
                for rec in self._tables.get(table, {}).values()
                if self._is_owned(table, rec, user_id) and _matches_filters(rec, filters)
            ]
            if order_by:
                rows.sort(
                    key=lambda r: (r.get(order_by) is None, str(r.get(order_by) or "")),
                    reverse=descending,
                )
            sliced = rows[offset : offset + limit]
            return copy.deepcopy(sliced)

    async def update(
        self,
        table: str,
        user_id: str,
        record_id: str,
        patch: dict[str, Any],
    ) -> dict[str, Any] | None:
        async with self._lock:
            store = self._tables.get(table, {})
            existing = store.get(str(record_id))
            if existing is None or not self._is_owned(table, existing, user_id):
                return None

            clean_patch = _serialize_value(copy.deepcopy(patch))
            clean_patch.pop("id", None)
            if table != "users":
                clean_patch.pop("user_id", None)
            clean_patch["updated_at"] = _now_iso()
            existing.update(clean_patch)
            return copy.deepcopy(existing)

    async def delete(self, table: str, user_id: str, record_id: str) -> bool:
        async with self._lock:
            store = self._tables.get(table, {})
            existing = store.get(str(record_id))
            if existing is None or not self._is_owned(table, existing, user_id):
                return False
            del store[str(record_id)]
            return True

    async def vector_search(
        self,
        table: str,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        embedding_field: str = "embedding",
    ) -> list[dict[str, Any]]:
        async with self._lock:
            scored: list[tuple[float, dict[str, Any]]] = []
            for rec in self._tables.get(table, {}).values():
                if not self._is_owned(table, rec, user_id):
                    continue
                if not _matches_filters(rec, filters):
                    continue
                emb = rec.get(embedding_field)
                if not isinstance(emb, list) or not emb:
                    continue
                sim = _cosine_similarity(query_embedding, emb)
                scored.append((sim, rec))

            scored.sort(key=lambda pair: pair[0], reverse=True)
            results: list[dict[str, Any]] = []
            for sim, rec in scored[:top_k]:
                entry = copy.deepcopy(rec)
                entry["score"] = round(sim, 6)
                results.append(entry)
            return results

    async def keyword_search(
        self,
        table: str,
        user_id: str,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        text_field: str = "content",
    ) -> list[dict[str, Any]]:
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        async with self._lock:
            scored: list[tuple[float, dict[str, Any]]] = []
            for rec in self._tables.get(table, {}).values():
                if not self._is_owned(table, rec, user_id):
                    continue
                if not _matches_filters(rec, filters):
                    continue
                text = str(rec.get(text_field) or "")
                score = _keyword_score(query_tokens, text)
                if score > 0.0:
                    scored.append((score, rec))

            scored.sort(key=lambda pair: pair[0], reverse=True)
            results: list[dict[str, Any]] = []
            for score, rec in scored[:top_k]:
                entry = copy.deepcopy(rec)
                entry["score"] = round(score, 6)
                results.append(entry)
            return results

    async def clear(self) -> None:
        """Remove all stored rows (useful in isolated test fixtures)."""
        async with self._lock:
            self._tables.clear()


class SupabaseDatabase(DatabaseBackend):
    """Async Supabase PostgREST + RPC persistence backend."""

    name = "supabase"

    def __init__(self, settings: Settings) -> None:
        self._base_url = f"{settings.SUPABASE_URL}/rest/v1"
        self._api_key = settings.SUPABASE_SERVICE_ROLE_KEY or settings.SUPABASE_ANON_KEY
        self._headers = {
            "apikey": self._api_key,
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }
        self._timeout = 15.0

    def _owner_field(self, table: str) -> str:
        return "id" if table == "users" else "user_id"

    def _raise_for_status(self, response: httpx.Response, table: str) -> None:
        if response.status_code == 409:
            try:
                body = response.json()
                pg_code = str(body.get("code") or "")
            except Exception:
                pg_code = ""
            if pg_code == "23505" or "23505" in response.text:
                raise DuplicateRecordError(f"Unique constraint violation in {table}: {response.text}")
            raise DatabaseError(
                f"Conflict error (409) on table {table!r}: {response.text}"
            )
        if response.status_code >= 400:
            raise DatabaseError(
                f"Supabase error ({response.status_code}) on table {table!r}: {response.text}"
            )

    async def insert(self, table: str, user_id: str, record: dict[str, Any]) -> dict[str, Any]:
        payload = _serialize_value(copy.deepcopy(record))
        payload[self._owner_field(table)] = user_id
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/{table}",
                headers=self._headers,
                json=payload,
            )
        self._raise_for_status(response, table)
        rows = response.json()
        return rows[0] if isinstance(rows, list) and rows else payload

    async def get(self, table: str, user_id: str, record_id: str) -> dict[str, Any] | None:
        owner = self._owner_field(table)
        params = {
            "id": f"eq.{record_id}",
            owner: f"eq.{user_id}",
            "select": "*",
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.get(
                f"{self._base_url}/{table}",
                headers=self._headers,
                params=params,
            )
        self._raise_for_status(response, table)
        rows = response.json()
        return rows[0] if rows else None

    async def list(
        self,
        table: str,
        user_id: str,
        filters: dict[str, Any] | None = None,
        limit: int = 100,
        offset: int = 0,
        order_by: str | None = "created_at",
        descending: bool = True,
    ) -> list[dict[str, Any]]:
        owner = self._owner_field(table)
        params: dict[str, str] = {
            owner: f"eq.{user_id}",
            "select": "*",
            "limit": str(limit),
            "offset": str(offset),
        }
        if order_by:
            params["order"] = f"{order_by}.{'desc' if descending else 'asc'}"
        if filters:
            for key, value in filters.items():
                if isinstance(value, (list, tuple, set)):
                    joined = ",".join(str(v) for v in value)
                    params[key] = f"in.({joined})"
                else:
                    params[key] = f"eq.{value}"

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.get(
                f"{self._base_url}/{table}",
                headers=self._headers,
                params=params,
            )
        self._raise_for_status(response, table)
        return list(response.json())

    async def update(
        self,
        table: str,
        user_id: str,
        record_id: str,
        patch: dict[str, Any],
    ) -> dict[str, Any] | None:
        owner = self._owner_field(table)
        clean_patch = _serialize_value(copy.deepcopy(patch))
        clean_patch.pop("id", None)
        if table != "users":
            clean_patch.pop("user_id", None)
        params = {"id": f"eq.{record_id}", owner: f"eq.{user_id}"}

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.patch(
                f"{self._base_url}/{table}",
                headers=self._headers,
                params=params,
                json=clean_patch,
            )
        self._raise_for_status(response, table)
        rows = response.json()
        return rows[0] if rows else None

    async def delete(self, table: str, user_id: str, record_id: str) -> bool:
        owner = self._owner_field(table)
        params = {"id": f"eq.{record_id}", owner: f"eq.{user_id}"}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.delete(
                f"{self._base_url}/{table}",
                headers=self._headers,
                params=params,
            )
        self._raise_for_status(response, table)
        rows = response.json()
        return bool(rows)

    async def vector_search(
        self,
        table: str,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        embedding_field: str = "embedding",
    ) -> list[dict[str, Any]]:
        if table == "memories":
            payload = {
                "query_embedding": query_embedding,
                "match_count": top_k,
                "p_memory_type": (filters or {}).get("memory_type"),
                "p_user_id": user_id,
            }
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/rpc/match_memories",
                    headers=self._headers,
                    json=payload,
                )
            self._raise_for_status(response, table)
            rows = list(response.json())
            for row in rows:
                row["score"] = row.get("similarity", 0.0)
                row.setdefault("user_id", user_id)
            return rows

        candidates = await self.list(table, user_id, filters=filters, limit=500)
        scored: list[tuple[float, dict[str, Any]]] = []
        for rec in candidates:
            emb = rec.get(embedding_field)
            if isinstance(emb, str) and emb.startswith("["):
                try:
                    import json as _json
                    emb = _json.loads(emb)
                except Exception:
                    emb = None
            if isinstance(emb, list) and emb:
                scored.append((_cosine_similarity(query_embedding, emb), rec))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        out: list[dict[str, Any]] = []
        for sim, rec in scored[:top_k]:
            rec["score"] = round(sim, 6)
            out.append(rec)
        return out

    async def keyword_search(
        self,
        table: str,
        user_id: str,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        text_field: str = "content",
    ) -> list[dict[str, Any]]:
        tokens = _tokenize(query)
        if not tokens:
            return []
        params: dict[str, str] = {
            self._owner_field(table): f"eq.{user_id}",
            "limit": str(max(top_k * 4, 25)),
            "select": "*",
        }
        or_clauses = ",".join(f"{text_field}.ilike.*{tok}*" for tok in tokens[:8])
        params["or"] = f"({or_clauses})"
        if filters:
            for key, value in filters.items():
                if isinstance(value, (list, tuple, set)):
                    joined = ",".join(str(v) for v in value)
                    params[key] = f"in.({joined})"
                else:
                    params[key] = f"eq.{value}"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.get(
                f"{self._base_url}/{table}",
                headers=self._headers,
                params=params,
            )
        self._raise_for_status(response, table)
        rows = list(response.json())
        for row in rows:
            row["score"] = round(_keyword_score(tokens, str(row.get(text_field) or "")), 6)
        rows = [r for r in rows if r["score"] > 0.0]
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:top_k]

    async def hybrid_search(
        self,
        table: str,
        user_id: str,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        rrf_k: int = 60,
        embedding_field: str = "embedding",
        text_field: str = "content",
    ) -> list[dict[str, Any]]:
        if table == "chunks":
            doc_ids = None
            if filters and "document_id" in filters:
                val = filters["document_id"]
                doc_ids = list(val) if isinstance(val, (list, tuple, set)) else [val]
            payload = {
                "query_text": query,
                "query_embedding": query_embedding,
                "match_count": top_k,
                "p_document_ids": doc_ids,
                "rrf_k": rrf_k,
                "p_user_id": user_id,
            }
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/rpc/match_chunks_hybrid",
                    headers=self._headers,
                    json=payload,
                )
            self._raise_for_status(response, table)
            rows = list(response.json())
            for row in rows:
                row.setdefault("user_id", user_id)
            return rows

        return await super().hybrid_search(
            table,
            user_id,
            query,
            query_embedding,
            top_k,
            filters,
            rrf_k,
            embedding_field,
            text_field,
        )


_db_instance: DatabaseBackend | None = None


def get_db() -> DatabaseBackend:
    """Return the singleton database backend configured by environment settings."""
    global _db_instance
    if _db_instance is None:
        settings = get_settings()
        if settings.is_supabase_configured:
            _db_instance = SupabaseDatabase(settings)
        else:
            _db_instance = InMemoryDatabase()
    return _db_instance


def reset_db(backend: DatabaseBackend | None = None) -> None:
    """Reset or inject the singleton database backend (primarily for tests)."""
    global _db_instance
    _db_instance = backend
