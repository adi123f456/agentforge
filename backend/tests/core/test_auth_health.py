"""Unit tests for `app.core.auth` fail-closed behavior and `app.main` `/health`."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

import pytest
from fastapi.testclient import TestClient

from app.core.auth import verify_hs256_jwt
from app.core.config import Settings, get_settings
from app.core.database import reset_db
from app.main import create_app


def _make_hs256_token(payload: dict[str, object], secret: str) -> str:
    header_b64 = base64.urlsafe_b64encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    payload_b64 = base64.urlsafe_b64encode(
        json.dumps(payload).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")
    return f"{header_b64}.{payload_b64}.{sig_b64}"


def test_verify_hs256_jwt_valid_and_expired() -> None:
    secret = "super-secret-test-key"
    token = _make_hs256_token(
        {"sub": "user-123", "email": "dev@example.com", "exp": time.time() + 60},
        secret,
    )
    decoded = verify_hs256_jwt(token, secret)
    assert decoded["sub"] == "user-123"

    expired = _make_hs256_token(
        {"sub": "user-123", "exp": time.time() - 10},
        secret,
    )
    with pytest.raises(ValueError, match="expired"):
        verify_hs256_jwt(expired, secret)

    with pytest.raises(ValueError, match="signature"):
        verify_hs256_jwt(token, "wrong-secret")


def test_health_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "")
    get_settings.cache_clear()
    reset_db(None)
    try:
        app = create_app()
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["database_backend"] == "memory"
        assert set(body["configured_providers"].keys()) == {"groq", "nvidia_nim", "anthropic"}
    finally:
        reset_db(None)
        get_settings.cache_clear()


def test_dev_auth_bypass_only_in_development() -> None:
    prod_cfg = Settings(APP_ENV="production", DEV_AUTH_BYPASS=True)
    assert prod_cfg.is_dev_auth_bypass_active is False

    dev_off = Settings(APP_ENV="development", DEV_AUTH_BYPASS=False)
    assert dev_off.is_dev_auth_bypass_active is False

    dev_on = Settings(APP_ENV="development", DEV_AUTH_BYPASS=True)
    assert dev_on.is_dev_auth_bypass_active is True
