"""API integration tests for `/api/automations` and `/api/leads` routers."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.automations import router as automations_module_router
from app.automations.security import SIGNATURE_HEADER, compute_webhook_signature
from app.core.auth import get_current_user
from app.core.config import Settings, get_settings
from app.core.database import InMemoryDatabase, get_db, reset_db
from app.core.schemas import UserProfile


def _build_test_app(
    *,
    db: InMemoryDatabase,
    user: UserProfile | None = None,
    dev_bypass: bool = True,
) -> FastAPI:
    app = FastAPI()
    app.include_router(automations_module_router)

    settings = Settings(APP_ENV="development", DEV_AUTH_BYPASS=dev_bypass)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = lambda: db
    if user is not None:
        app.dependency_overrides[get_current_user] = lambda: user
    return app


def test_automations_crud_trigger_idempotency_and_cron_validation() -> None:
    db = InMemoryDatabase()
    reset_db(db)
    user = UserProfile(id="user-alpha", email="alpha@example.com")
    client = TestClient(_build_test_app(db=db, user=user))

    # Template endpoint
    tpl_resp = client.get("/api/automations/templates/lead-qualification")
    assert tpl_resp.status_code == 200
    tpl = tpl_resp.json()
    assert tpl["name"] == "Lead Research & HITL Outreach"
    assert len(tpl["steps"]) == 4

    # Cron validation endpoint
    cron_ok = client.post("/api/automations/cron/validate", json={"expression": "0 9 * * 1-5", "count": 3})
    assert cron_ok.status_code == 200
    assert cron_ok.json()["valid"] is True
    assert len(cron_ok.json()["next_runs"]) == 3

    cron_bad = client.post("/api/automations/cron/validate", json={"expression": "99 * * * *"})
    assert cron_bad.status_code == 200
    assert cron_bad.json()["valid"] is False

    # Reject invalid cron on automation creation
    bad_create = client.post(
        "/api/automations",
        json={
            "name": "Bad Cron",
            "trigger_type": "schedule",
            "trigger_config": {"trigger_kind": "cron", "cron": "bad cron"},
            "steps": [],
        },
    )
    assert bad_create.status_code == 400

    # Create automation with secret and verify secret is redacted in API responses
    tpl["webhook_secret"] = "top-secret-hook-value"
    create_resp = client.post("/api/automations", json=tpl)
    assert create_resp.status_code == 201
    auto = create_resp.json()
    auto_id = auto["id"]
    assert auto["webhook_secret"] is None
    assert auto["trigger_config"]["has_webhook_secret"] is True

    # List & get
    list_resp = client.get("/api/automations?is_active=true")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1

    get_resp = client.get(f"/api/automations/{auto_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == auto_id

    # Manual trigger with idempotency key + replay detection
    payload = {
        "event": "lead.created",
        "idempotency_key": "api-idem-001",
        "data": tpl["trigger_config"]["sample_payload"]["data"],
    }
    run1 = client.post(f"/api/automations/{auto_id}/trigger", json=payload)
    assert run1.status_code == 200
    assert run1.json()["status"] == "succeeded"
    assert "x-idempotency-replayed" not in {k.lower() for k in run1.headers.keys()}

    run2 = client.post(f"/api/automations/{auto_id}/trigger", json=payload)
    assert run2.status_code == 200
    assert run2.json()["id"] == run1.json()["id"]
    assert run2.headers.get("X-Idempotency-Replayed") == "true"

    # Run history endpoint contains single deduplicated run
    runs_resp = client.get(f"/api/automations/{auto_id}/runs")
    assert runs_resp.status_code == 200
    assert runs_resp.json()["total"] == 1

    # Delete automation
    del_resp = client.delete(f"/api/automations/{auto_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/automations/{auto_id}").status_code == 404


def test_webhook_hmac_verification_and_fail_closed() -> None:
    db = InMemoryDatabase()
    reset_db(db)
    user = UserProfile(id="user-hook", email="hook@example.com")
    app = _build_test_app(db=db, user=user, dev_bypass=True)
    client = TestClient(app)

    secret = "whsec_unit_test_signing_key"
    created = client.post(
        "/api/automations",
        json={
            "name": "Signed Webhook",
            "trigger_type": "webhook",
            "webhook_secret": secret,
            "steps": [{"id": "s1", "name": "Notify", "action_type": "notify", "config": {"channel": "slack"}}],
        },
    )
    assert created.status_code == 201
    auto_id = created.json()["id"]

    body_dict = {"event": "lead.webhook", "idempotency_key": "wh-idem-1", "data": {"name": "Sam"}}
    raw_body = json.dumps(body_dict).encode("utf-8")

    # Missing signature without Bearer token fails closed (401)
    unauth = client.post(
        f"/api/automations/webhook/{auto_id}",
        content=raw_body,
        headers={"Content-Type": "application/json"},
    )
    assert unauth.status_code == 401

    # Invalid signature fails closed (401)
    bad_sig = client.post(
        f"/api/automations/webhook/{auto_id}",
        content=raw_body,
        headers={
            "Content-Type": "application/json",
            SIGNATURE_HEADER: "sha256=" + "0" * 64,
        },
    )
    assert bad_sig.status_code == 401

    # Valid HMAC-SHA256 signature succeeds (200) without Bearer token
    valid_sig = compute_webhook_signature(raw_body, secret)
    ok_resp = client.post(
        f"/api/automations/webhook/{auto_id}",
        content=raw_body,
        headers={
            "Content-Type": "application/json",
            SIGNATURE_HEADER: valid_sig,
        },
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["status"] == "succeeded"

    # Replaying same webhook payload with same idempotency key deduplicates
    replay_resp = client.post(
        f"/api/automations/webhook/{auto_id}",
        content=raw_body,
        headers={
            "Content-Type": "application/json",
            SIGNATURE_HEADER: valid_sig,
        },
    )
    assert replay_resp.status_code == 200
    assert replay_resp.json()["id"] == ok_resp.json()["id"]
    assert replay_resp.headers.get("X-Idempotency-Replayed") == "true"


def test_leads_endpoints_and_user_isolation() -> None:
    db = InMemoryDatabase()
    reset_db(db)
    user_a = UserProfile(id="user-a", email="a@example.com")
    user_b = UserProfile(id="user-b", email="b@example.com")

    client_a = TestClient(_build_test_app(db=db, user=user_a))
    client_b = TestClient(_build_test_app(db=db, user=user_b))

    created = client_a.post(
        "/api/leads",
        json={
            "name": "Jordan Lee",
            "email": "jordan@vertexai.io",
            "company": "Vertex Ops",
            "role": "Head of AI",
            "source": "demo",
            "notes": "Enterprise budget approved for Q3 pilot with SOC2 requirements.",
        },
    )
    assert created.status_code == 201
    lead = created.json()
    assert lead["user_id"] == "user-a"
    assert lead["status"] == "new"

    # User B cannot see or score User A's lead
    assert client_b.get("/api/leads").json()["total"] == 0
    assert client_b.post(f"/api/leads/{lead['id']}/score").status_code == 404

    # Score lead as User A
    score_resp = client_a.post(f"/api/leads/{lead['id']}/score")
    assert score_resp.status_code == 200
    score_data = score_resp.json()
    assert score_data["lead_id"] == lead["id"]
    assert score_data["tier"] == "hot"
    assert score_data["score"] >= 75.0
    assert len(score_data["reasons"]) > 0

    qualified_list = client_a.get("/api/leads?status=qualified")
    assert qualified_list.status_code == 200
    assert qualified_list.json()["total"] == 1
    assert qualified_list.json()["items"][0]["score"] == score_data["score"]
