"""Unit tests for `InMemoryDatabase` CRUD, user isolation, uniqueness, and search."""

from __future__ import annotations

import pytest

from app.core.database import DuplicateRecordError, InMemoryDatabase


async def test_crud_and_user_isolation() -> None:
    db = InMemoryDatabase()

    created = await db.insert("documents", "user-a", {"filename": "secret.pdf", "page_count": 3})
    doc_id = created["id"]

    # Owner can read, list, update, and delete
    fetched = await db.get("documents", "user-a", doc_id)
    assert fetched is not None and fetched["filename"] == "secret.pdf"

    # Other user is strictly isolated
    assert await db.get("documents", "user-b", doc_id) is None
    assert await db.list("documents", "user-b") == []
    assert await db.update("documents", "user-b", doc_id, {"filename": "hacked.pdf"}) is None
    assert await db.delete("documents", "user-b", doc_id) is False

    # Owner update ignores attempts to reassign user_id or id
    updated = await db.update(
        "documents",
        "user-a",
        doc_id,
        {"filename": "renamed.pdf", "user_id": "user-b", "id": "other-id"},
    )
    assert updated is not None
    assert updated["id"] == doc_id
    assert updated["user_id"] == "user-a"
    assert updated["filename"] == "renamed.pdf"

    assert await db.delete("documents", "user-a", doc_id) is True
    assert await db.get("documents", "user-a", doc_id) is None


async def test_idempotency_key_uniqueness_constraint() -> None:
    db = InMemoryDatabase()
    await db.insert(
        "automation_runs",
        "user-a",
        {"automation_id": "auto-1", "idempotency_key": "webhook-123", "status": "queued"},
    )

    with pytest.raises(DuplicateRecordError):
        await db.insert(
            "automation_runs",
            "user-a",
            {"automation_id": "auto-1", "idempotency_key": "webhook-123", "status": "queued"},
        )


async def test_vector_keyword_and_hybrid_search() -> None:
    db = InMemoryDatabase()
    await db.insert(
        "chunks",
        "user-a",
        {
            "document_id": "d1",
            "content": "Quarterly revenue increased by 25 percent in Q4.",
            "embedding": [1.0, 0.0, 0.0],
        },
    )
    await db.insert(
        "chunks",
        "user-a",
        {
            "document_id": "d1",
            "content": "Employee onboarding guidelines and laptop setup.",
            "embedding": [0.0, 1.0, 0.0],
        },
    )
    await db.insert(
        "chunks",
        "user-b",
        {
            "document_id": "d2",
            "content": "Quarterly revenue confidential from another tenant.",
            "embedding": [1.0, 0.0, 0.0],
        },
    )

    vec_hits = await db.vector_search("chunks", "user-a", [0.95, 0.05, 0.0], top_k=2)
    assert len(vec_hits) == 2
    assert "revenue" in vec_hits[0]["content"].lower()
    assert all(hit["user_id"] == "user-a" for hit in vec_hits)

    kw_hits = await db.keyword_search("chunks", "user-a", "onboarding laptop", top_k=2)
    assert len(kw_hits) == 1
    assert "onboarding" in kw_hits[0]["content"].lower()

    hybrid_hits = await db.hybrid_search(
        "chunks",
        "user-a",
        "quarterly revenue",
        [0.9, 0.1, 0.0],
        top_k=2,
    )
    assert len(hybrid_hits) >= 1
    assert "revenue" in hybrid_hits[0]["content"].lower()
    assert hybrid_hits[0]["score"] > 0
