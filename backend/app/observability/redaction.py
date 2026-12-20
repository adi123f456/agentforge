"""Secret redaction utilities for AgentForge observability.

Recursively masks sensitive dictionary keys (credentials, authorization headers,
API keys, bearer tokens, cookies, JWTs) and scrubs common secret token formats
from arbitrary text strings before data is written to structured logs, trace
records, or external Langfuse ingestion payloads.
"""

from __future__ import annotations

import re
from typing import Any

REDACTED = "[REDACTED]"

_SAFE_TOKEN_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "max_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "input_tokens",
        "output_tokens",
        "token_count",
        "token_usage",
        "tokens",
        "tokens_per_second",
    }
)

_SENSITIVE_KEY_EXACT: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "x-auth-token",
        "api_key",
        "apikey",
        "api-key",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "bearer",
        "secret",
        "client_secret",
        "webhook_secret",
        "password",
        "passwd",
        "pwd",
        "credential",
        "credentials",
        "private_key",
        "service_role_key",
        "supabase_service_role_key",
        "supabase_anon_key",
        "supabase_jwt_secret",
        "langfuse_secret_key",
        "langfuse_public_key",
        "groq_api_key",
        "nim_api_key",
        "anthropic_api_key",
        "jwt",
    }
)

_SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "api_key",
    "apikey",
    "api-key",
    "private_key",
    "authorization",
    "credential",
    "service_role",
    "access_token",
    "refresh_token",
    "auth_token",
    "id_token",
    "bearer_token",
    "cookie",
)

# Compiled patterns targeting well-known secret formats inside free text.
_SECRET_TEXT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Authorization headers: Bearer / Basic tokens
    (
        re.compile(r"(?i)(authorization\s*[:=]\s*['\"]?)(bearer|basic)\s+[A-Za-z0-9\-._~+/]+=*"),
        rf"\1\2 {REDACTED}",
    ),
    (
        re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9\-._~+/]{12,}=*"),
        rf"\1 {REDACTED}",
    ),
    # JWTs (three base64url segments beginning with eyJ)
    (
        re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"),
        REDACTED,
    ),
    # Anthropic / OpenAI / Groq / NVIDIA NIM / Langfuse / GitHub / Slack / Google keys
    (
        re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{12,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bsk-lf-[A-Za-z0-9_\-]{8,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bpk-lf-[A-Za-z0-9_\-]{8,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bgsk_[A-Za-z0-9_\-]{12,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bnvapi-[A-Za-z0-9_\-]{12,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
        REDACTED,
    ),
    (
        re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
        REDACTED,
    ),
    # Key=value or JSON-style inline secrets (e.g., api_key="abc123", password=xyz)
    (
        re.compile(
            r"(?i)([\"']?(?:api[_-]?key|secret|password|passwd|access[_-]?token|refresh[_-]?token|client[_-]?secret|webhook[_-]?secret)[\"']?\s*[:=]\s*[\"']?)([^\s\"',;&\}]{4,})"
        ),
        rf"\1{REDACTED}",
    ),
)

_MAX_RECURSION_DEPTH = 10


def is_sensitive_key(key: str) -> bool:
    """Return True when a mapping key likely holds a credential or secret."""
    normalized = key.strip().lower()
    if normalized in _SAFE_TOKEN_METRIC_KEYS:
        return False
    if normalized in _SENSITIVE_KEY_EXACT:
        return True
    return any(fragment in normalized for fragment in _SENSITIVE_KEY_SUBSTRINGS)


def redact_text(value: str) -> str:
    """Scrub bearer tokens, JWTs, API keys, and inline secrets from a string."""
    if not value:
        return value
    scrubbed = value
    for pattern, replacement in _SECRET_TEXT_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


def redact_data(
    value: Any,
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> Any:
    """Recursively redact sensitive keys and secret patterns in nested structures."""
    if value is None or isinstance(value, (bool, int, float)):
        return value

    if isinstance(value, str):
        return redact_text(value)

    if _depth >= _MAX_RECURSION_DEPTH:
        return "[TRUNCATED]"

    if _seen is None:
        _seen = set()

    obj_id = id(value)
    if obj_id in _seen:
        return "[CYCLE]"

    if isinstance(value, dict):
        _seen.add(obj_id)
        try:
            result: dict[str, Any] = {}
            for raw_key, raw_val in value.items():
                key = str(raw_key)
                if is_sensitive_key(key):
                    result[key] = REDACTED
                else:
                    result[key] = redact_data(raw_val, _depth=_depth + 1, _seen=_seen)
            return result
        finally:
            _seen.discard(obj_id)

    if isinstance(value, (list, tuple, set)):
        _seen.add(obj_id)
        try:
            items = [redact_data(item, _depth=_depth + 1, _seen=_seen) for item in value]
            return items if isinstance(value, list) else items
        finally:
            _seen.discard(obj_id)

    return redact_text(str(value))
