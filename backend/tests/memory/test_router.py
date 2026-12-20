"""API integration tests for `/api/memory` and `/api/approvals` routers."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.auth import get_current_user
from app.core.database import InMemoryDatabase, reset_db
from app.core.schemas import UserProfile
from app.memory import HITLManager, router as memory_hitl_router


def _build_test_app(db: InMemoryDatabase, current_user_box: dict[str, UserProfile]) -> FastAPI:
    app = FastAPI()
    reset_db(db)

    async def _override_user() -> UserProfile:
        return current_user_box["user"]

    app.dependency_overrides[get_current_user] = _override_user
    app.include_router(memory_hitl_router)
    return app


def test_unauthenticated_requests_fail_closed_401() -> None:
    app = FastAPI()
    app.include_router(memory_hitl_router)
    client = TestClient(app)

    assert client.get("/api/memory/conversations").status_code == 401
    assert client.get("/api/approvals").status_code == 401
    assert client.post("/api/memory/search", json={"query": "hello"}).status_code == 401


@pytest.mark.asyncio
async def test_memory_and_approvals_endpoints_end_to_end() -> None:
    db = InMemoryDatabase()
    user_a = UserProfile(id="user-a", email="a@example.com")
    user_b = UserProfile(id="user-b", email="b@example.com")
    current_user_box = {"user": user_a}
    app = _build_test_app(db, current_user_box)
    client = TestClient(app)

    # Conversations CRUD
    create_resp = client.post(
        "/api/memory/conversations",
        json={"title": "Sprint Planning", "model_tier": "mid"},
    )
    assert create_resp.status_code == 201
    convo_id = create_resp.json()["id"]

    list_resp = client.get("/api/memory/conversations?limit=10&offset=0")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1

    get_resp = client.get(f"/api/memory/conversations/{convo_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["title"] == "Sprint Planning"

    # Cross-user isolation on conversations
    current_user_box["user"] = user_b
    assert client.get(f"/api/memory/conversations/{convo_id}").status_code == 404
    assert client.delete(f"/api/memory/conversations/{convo_id}").status_code == 404
    current_user_box["user"] = user_a

    # Memory items CRUD + search
    mem_resp = client.post(
        "/api/memory/items",
        json={
            "content": "Deployment runs via GitHub Actions on main branch.",
            "memory_type": "long",
            "importance": 0.85,
            "conversation_id": convo_id,
        },
    )
    assert mem_resp.status_code == 201
    mem_id = mem_resp.json()["id"]

    list_mem_resp = client.get("/api/memory/items?memory_type=long")
    assert list_mem_resp.status_code == 200
    assert list_mem_resp.json()["total"] == 1

    search_resp = client.post(
        "/api/memory/search",
        json={"query": "GitHub Actions deployment", "top_k": 3},
    )
    assert search_resp.status_code == 200
    assert len(search_resp.json()["items"]) == 1
    assert search_resp.json()["items"][0]["id"] == mem_id

    # Cross-user cannot see or delete user_a's memory
    current_user_box["user"] = user_b
    assert client.post("/api/memory/search", json={"query": "GitHub Actions"}).json()["items"] == []
    assert client.delete(f"/api/memory/items/{mem_id}").status_code == 404
    current_user_box["user"] = user_a

    # Delete own memory & conversation
    assert client.delete(f"/api/memory/items/{mem_id}").status_code == 204
    assert client.delete(f"/api/memory/conversations/{convo_id}").status_code == 204

    # Seed pending approvals directly via HITLManager
    hitl = HITLManager(db=db)
    pending = await hitl.create_approval(
        user_id=user_a.id,
        tool_name="send_email",
        tool_args={"to": "ops@example.com", "body": "Restart cluster"},
        reason="High-impact action",
        paused_state={"step_index": 1, "run_id": "run-123"},
    )

    approvals_list = client.get("/api/approvals?status=pending")
    assert approvals_list.status_code == 200
    assert approvals_list.json()["total"] == 1
    assert approvals_list.json()["items"][0]["id"] == pending.id

    approval_detail = client.get(f"/api/approvals/{pending.id}")
    assert approval_detail.status_code == 200
    assert approval_detail.json()["tool_name"] == "send_email"

    # Cross-user cannot read or resolve user_a's approval
    current_user_box["user"] = user_b
    assert client.get(f"/api/approvals/{pending.id}").status_code == 404
    assert (
        client.post(f"/api/approvals/{pending.id}/action", json={"action": "approve"}).status_code
        == 404
    )
    current_user_box["user"] = user_a

    # Edit without edited_args returns 422
    bad_edit = client.post(
        f"/api/approvals/{pending.id}/action",
        json={"action": "edit"},
    )
    assert bad_edit.status_code == 422

    # Valid edit resolves approval
    ok_edit = client.post(
        f"/api/approvals/{pending.id}/action",
        json={
            "action": "edit",
            "edited_args": {"to": "oncall@example.com", "body": "Inspect cluster"},
            "reviewer_note": "Avoid full restart",
        },
    )
    assert ok_edit.status_code == 200
    assert ok_edit.json()["status"] == "edited"
    assert ok_edit.json()["edited_args"]["to"] == "oncall@example.com"

    # Re-deciding resolved approval returns 409 Conflict
    double_action = client.post(
        f"/api/approvals/{pending.id}/action",
        json={"action": "approve"},
    )
    assert double_action.status_code == 409
    assert double_action.json()["detail"]["code"] == "invalid_transition"

    # Status filter reflects resolved state
    assert client.get("/api/approvals?status=pending").json()["total"] == 0
    assert client.get("/api/approvals?status=edited").json()["total"] == 1
