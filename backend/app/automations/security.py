"""Webhook signature verification and secret handling for automations.

Provides constant-time HMAC-SHA256 verification for incoming webhook requests
via the ``X-Webhook-Signature`` header. Secrets are never hardcoded in source
code: they are resolved strictly from the automation record or an explicitly
named environment variable.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from collections.abc import Mapping
from typing import Any

SIGNATURE_HEADER = "X-Webhook-Signature"
SIGNATURE_PREFIX = "sha256="
DEFAULT_WEBHOOK_SECRET_ENV = "AUTOMATION_WEBHOOK_SECRET"


def generate_webhook_secret(num_bytes: int = 32) -> str:
    """Generate a cryptographically secure random webhook signing secret."""
    return secrets.token_urlsafe(num_bytes)


def compute_webhook_signature(payload: bytes, secret: str) -> str:
    """Compute a ``sha256=<hex>`` HMAC-SHA256 signature for a raw request body."""
    if not secret:
        raise ValueError("Webhook signing secret must not be empty.")
    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"{SIGNATURE_PREFIX}{digest}"


def _normalize_signature(signature_header: str) -> str:
    value = signature_header.strip()
    if value.lower().startswith(SIGNATURE_PREFIX):
        return value[len(SIGNATURE_PREFIX) :].strip().lower()
    return value.lower()


def verify_webhook_signature(
    payload: bytes,
    signature_header: str | None,
    secret: str | None,
) -> bool:
    """Verify an HMAC-SHA256 webhook signature in constant time.

    Fails closed (returns ``False``) if the signature header or secret is empty,
    or if the provided header does not contain a valid hexadecimal digest.
    Accepts both ``sha256=<hex>`` and raw ``<hex>`` header formats.
    """
    if not signature_header or not secret:
        return False

    provided = _normalize_signature(signature_header)
    if not provided or len(provided) != 64:
        return False

    try:
        bytes.fromhex(provided)
    except ValueError:
        return False

    expected_full = compute_webhook_signature(payload, secret)
    expected = expected_full[len(SIGNATURE_PREFIX) :].lower()
    return hmac.compare_digest(provided.encode("ascii"), expected.encode("ascii"))


def resolve_webhook_secret(
    automation_data: Mapping[str, Any],
    *,
    env_var_name: str | None = None,
) -> str | None:
    """Resolve the active webhook secret for an automation without hardcoding.

    Precedence:
    1. ``automation_data["webhook_secret"]`` (per-automation stored secret)
    2. Environment variable specified by ``env_var_name`` argument
    3. Environment variable named in ``trigger_config["secret_env"]``
    4. Process environment variable ``AUTOMATION_WEBHOOK_SECRET`` (if set)
    """
    stored = automation_data.get("webhook_secret")
    if isinstance(stored, str) and stored.strip():
        return stored.strip()

    trigger_config = automation_data.get("trigger_config") or {}
    candidate_envs: list[str] = []
    if env_var_name:
        candidate_envs.append(env_var_name)
    if isinstance(trigger_config, Mapping):
        cfg_env = trigger_config.get("secret_env")
        if isinstance(cfg_env, str) and cfg_env.strip():
            candidate_envs.append(cfg_env.strip())
    candidate_envs.append(DEFAULT_WEBHOOK_SECRET_ENV)

    for var_name in candidate_envs:
        val = os.getenv(var_name)
        if val and val.strip():
            return val.strip()

    return None


def is_safe_outbound_url(url: str) -> bool:
    """Reject non-HTTP(S) schemes and empty hosts for outbound webhook steps."""
    from urllib.parse import urlparse

    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        return False
    return bool(parsed.netloc)
