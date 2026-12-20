"""Structured JSON logging and request/trace correlation contextvars.

Provides `JsonFormatter` emitting single-line UTC ISO-8601 JSON log records
enriched with `request_id`, `user_id`, and `trace_id` pulled from
`contextvars`, plus automatic secret redaction for messages, extras, and
exception tracebacks.
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any, Sequence

from app.observability.redaction import redact_data, redact_text

request_id_var: ContextVar[str | None] = ContextVar("agentforge_request_id", default=None)
trace_id_var: ContextVar[str | None] = ContextVar("agentforge_trace_id", default=None)
user_id_var: ContextVar[str | None] = ContextVar("agentforge_user_id", default=None)

_STANDARD_RECORD_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


def get_request_id() -> str | None:
    """Return the active correlation `request_id` for the current async context."""
    return request_id_var.get()


def set_request_id(request_id: str | None) -> Token[str | None]:
    """Set the active `request_id` contextvar and return its reset token."""
    return request_id_var.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    """Restore the previous `request_id` contextvar value."""
    request_id_var.reset(token)


def get_trace_id() -> str | None:
    """Return the active `trace_id` for the current async context."""
    return trace_id_var.get()


def set_trace_id(trace_id: str | None) -> Token[str | None]:
    """Set the active `trace_id` contextvar and return its reset token."""
    return trace_id_var.set(trace_id)


def reset_trace_id(token: Token[str | None]) -> None:
    """Restore the previous `trace_id` contextvar value."""
    trace_id_var.reset(token)


def get_user_id() -> str | None:
    """Return the active `user_id` for the current async context."""
    return user_id_var.get()


def set_user_id(user_id: str | None) -> Token[str | None]:
    """Set the active `user_id` contextvar and return its reset token."""
    return user_id_var.set(user_id)


def reset_user_id(token: Token[str | None]) -> None:
    """Restore the previous `user_id` contextvar value."""
    user_id_var.reset(token)


class JsonFormatter(logging.Formatter):
    """Logging formatter emitting redacted single-line UTC JSON records."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
        payload: dict[str, Any] = {
            "timestamp": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
            "request_id": getattr(record, "request_id", None) or request_id_var.get(),
            "user_id": getattr(record, "user_id", None) or user_id_var.get(),
            "trace_id": getattr(record, "trace_id", None) or trace_id_var.get(),
        }

        extra_fields: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key in {"request_id", "user_id", "trace_id"}:
                continue
            if key.startswith("_"):
                continue
            extra_fields[key] = value

        if extra_fields:
            payload.update(redact_data(extra_fields))

        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        elif record.exc_text:
            payload["exception"] = redact_text(str(record.exc_text))

        if record.stack_info:
            payload["stack_info"] = redact_text(self.formatStack(record.stack_info))

        return json.dumps(payload, default=str, ensure_ascii=False)


class CorrelationFilter(logging.Filter):
    """Attach active correlation contextvars onto each `LogRecord` at emit time."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "request_id", None) is None:
            record.request_id = request_id_var.get()
        if getattr(record, "user_id", None) is None:
            record.user_id = user_id_var.get()
        if getattr(record, "trace_id", None) is None:
            record.trace_id = trace_id_var.get()
        return True


def configure_logging(
    level: str = "INFO",
    logger_names: Sequence[str] | None = None,
) -> logging.Logger:
    """Configure structured JSON logging idempotently on root or named loggers."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    targets = [logging.getLogger(name) for name in logger_names] if logger_names else [logging.getLogger()]

    for target in targets:
        target.setLevel(numeric_level)
        has_json_handler = any(
            isinstance(handler.formatter, JsonFormatter) for handler in target.handlers
        )
        if not has_json_handler:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(JsonFormatter())
            handler.addFilter(CorrelationFilter())
            target.addHandler(handler)
        if not any(isinstance(flt, CorrelationFilter) for flt in target.filters):
            target.addFilter(CorrelationFilter())
        if logger_names:
            target.propagate = False

    return targets[0]
