"""Tests for structured JSON logging, contextvars, and secret redaction."""

from __future__ import annotations

import json
import logging
from datetime import datetime

from app.observability.logging import (
    JsonFormatter,
    configure_logging,
    reset_request_id,
    reset_trace_id,
    reset_user_id,
    set_request_id,
    set_trace_id,
    set_user_id,
)
from app.observability.redaction import REDACTED, redact_data, redact_text


def test_redact_text_masks_common_secrets() -> None:
    jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    sample = (
        f"Authorization: Bearer supersecret_bearer_token_123456 | "
        f"jwt={jwt} | "
        f"groq=gsk_1234567890abcdefghij | "
        f"nim=nvapi-1234567890abcdefghij | "
        f"anthropic=sk-ant-api03-1234567890abcdefghij | "
        f"lf_pub=pk-lf-abcdef123456 | lf_sec=sk-lf-abcdef123456 | "
        f'password="my-very-secret-password"'
    )
    scrubbed = redact_text(sample)

    assert "supersecret_bearer_token_123456" not in scrubbed
    assert jwt not in scrubbed
    assert "gsk_1234567890abcdefghij" not in scrubbed
    assert "nvapi-1234567890abcdefghij" not in scrubbed
    assert "sk-ant-api03-1234567890abcdefghij" not in scrubbed
    assert "pk-lf-abcdef123456" not in scrubbed
    assert "sk-lf-abcdef123456" not in scrubbed
    assert "my-very-secret-password" not in scrubbed
    assert REDACTED in scrubbed


def test_redact_data_preserves_token_counts_and_masks_sensitive_keys() -> None:
    nested: dict[str, object] = {
        "api_key": "sk-12345678901234567890",
        "headers": {
            "Authorization": "Bearer abcdefghijklmnopqrstuvwxyz",
            "X-Custom": "safe-value",
        },
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "total_tokens": 165,
            "max_tokens": 1024,
        },
        "nested_list": [{"client_secret": "top-secret"}, "hello gsk_1234567890abcdef"],
    }
    redacted = redact_data(nested)

    assert redacted["api_key"] == REDACTED
    assert redacted["headers"]["Authorization"] == REDACTED
    assert redacted["headers"]["X-Custom"] == "safe-value"
    assert redacted["usage"]["prompt_tokens"] == 120
    assert redacted["usage"]["completion_tokens"] == 45
    assert redacted["usage"]["total_tokens"] == 165
    assert redacted["usage"]["max_tokens"] == 1024
    assert redacted["nested_list"][0]["client_secret"] == REDACTED
    assert "gsk_1234567890abcdef" not in redacted["nested_list"][1]


def test_redact_data_handles_cycles() -> None:
    cyclic: dict[str, object] = {"name": "root"}
    cyclic["self"] = cyclic
    result = redact_data(cyclic)
    assert result["name"] == "root"
    assert result["self"] == "[CYCLE]"


def test_json_formatter_attaches_contextvars_and_redacts_extras() -> None:
    formatter = JsonFormatter()
    req_tok = set_request_id("req-abc-123")
    trace_tok = set_trace_id("trace-xyz-789")
    user_tok = set_user_id("user-42")
    try:
        record = logging.LogRecord(
            name="agentforge.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="Calling provider with token Bearer secret_token_value_99999",
            args=(),
            exc_info=None,
        )
        record.api_key = "sk-ant-should-not-leak-123456"
        record.latency_ms = 42.5

        output = formatter.format(record)
        parsed = json.loads(output)

        assert parsed["level"] == "INFO"
        assert parsed["logger"] == "agentforge.test"
        assert parsed["request_id"] == "req-abc-123"
        assert parsed["trace_id"] == "trace-xyz-789"
        assert parsed["user_id"] == "user-42"
        assert parsed["latency_ms"] == 42.5
        assert parsed["api_key"] == REDACTED
        assert "secret_token_value_99999" not in parsed["message"]
        # UTC ISO-8601 timestamp check
        ts = datetime.fromisoformat(parsed["timestamp"])
        assert ts.tzinfo is not None
    finally:
        reset_user_id(user_tok)
        reset_trace_id(trace_tok)
        reset_request_id(req_tok)


def test_json_formatter_redacts_exception_traceback() -> None:
    formatter = JsonFormatter()
    try:
        raise RuntimeError("Failed auth with api_key=super_secret_12345")
    except RuntimeError:
        import sys

        record = logging.LogRecord(
            name="agentforge.err",
            level=logging.ERROR,
            pathname=__file__,
            lineno=20,
            msg="Unhandled failure",
            args=(),
            exc_info=sys.exc_info(),
        )
        parsed = json.loads(formatter.format(record))
        assert "exception" in parsed
        assert "super_secret_12345" not in parsed["exception"]
        assert REDACTED in parsed["exception"]


def test_configure_logging_is_idempotent() -> None:
    logger_name = "agentforge.test.idempotent"
    logger = configure_logging(level="DEBUG", logger_names=[logger_name])
    count_first = len(logger.handlers)
    configure_logging(level="INFO", logger_names=[logger_name])
    assert len(logger.handlers) == count_first
    assert logger.level == logging.INFO
