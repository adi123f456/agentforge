"""Unit tests for constant-time webhook HMAC-SHA256 verification."""

from __future__ import annotations

import pytest

from app.automations.security import (
    compute_webhook_signature,
    generate_webhook_secret,
    is_safe_outbound_url,
    resolve_webhook_secret,
    verify_webhook_signature,
)


def test_compute_and_verify_webhook_signature() -> None:
    secret = generate_webhook_secret()
    body = b'{"event":"lead.created","data":{"email":"ceo@acme.io"}}'

    sig_prefixed = compute_webhook_signature(body, secret)
    assert sig_prefixed.startswith("sha256=")
    assert verify_webhook_signature(body, sig_prefixed, secret) is True

    raw_hex = sig_prefixed.removeprefix("sha256=")
    assert verify_webhook_signature(body, raw_hex, secret) is True

    # Tampered payload or wrong secret must fail closed
    assert verify_webhook_signature(body + b" ", sig_prefixed, secret) is False
    assert verify_webhook_signature(body, sig_prefixed, "different-secret") is False


@pytest.mark.parametrize(
    "header,secret",
    [
        (None, "secret"),
        ("", "secret"),
        ("sha256=", "secret"),
        ("sha256=not-hex", "secret"),
        ("sha256=abcd", "secret"),
        ("sha256=" + "a" * 64, None),
        ("sha256=" + "a" * 64, ""),
    ],
)
def test_verify_webhook_signature_fails_closed(header: str | None, secret: str | None) -> None:
    assert verify_webhook_signature(b"{}", header, secret) is False


def test_resolve_webhook_secret_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTOM_HOOK_SECRET", "env-custom")
    monkeypatch.setenv("AUTOMATION_WEBHOOK_SECRET", "env-default")

    assert resolve_webhook_secret({"webhook_secret": "record-secret", "trigger_config": {"secret_env": "CUSTOM_HOOK_SECRET"}}) == "record-secret"
    assert resolve_webhook_secret({"webhook_secret": None, "trigger_config": {"secret_env": "CUSTOM_HOOK_SECRET"}}) == "env-custom"
    assert resolve_webhook_secret({"webhook_secret": None, "trigger_config": {}}) == "env-default"

    monkeypatch.delenv("CUSTOM_HOOK_SECRET")
    monkeypatch.delenv("AUTOMATION_WEBHOOK_SECRET")
    assert resolve_webhook_secret({"webhook_secret": None, "trigger_config": {}}) is None


def test_is_safe_outbound_url() -> None:
    assert is_safe_outbound_url("https://hooks.example.com/callback") is True
    assert is_safe_outbound_url("http://localhost:8080/hook") is True
    assert is_safe_outbound_url("file:///etc/passwd") is False
    assert is_safe_outbound_url("ftp://example.com/file") is False
    assert is_safe_outbound_url("https://") is False
