"""AgentForge Observability domain package.

Exports structured JSON logging (`JsonFormatter`, `configure_logging`),
request/trace correlation contextvars, secret redaction helpers, async trace
and span collection (`Tracer`, `start_trace`, `start_span`), graceful Langfuse
REST ingestion (`LangfuseClient`), HTTP middleware and global error handlers
(`install_observability`), and the `/api/observability` FastAPI `router`.
"""

from app.observability.langfuse_client import (
    LangfuseClient,
    LangfuseExportResult,
    get_langfuse_client,
    reset_langfuse_client,
)
from app.observability.logging import (
    CorrelationFilter,
    JsonFormatter,
    configure_logging,
    get_request_id,
    get_trace_id,
    get_user_id,
    request_id_var,
    reset_request_id,
    reset_trace_id,
    reset_user_id,
    set_request_id,
    set_trace_id,
    set_user_id,
    trace_id_var,
    user_id_var,
)
from app.observability.middleware import (
    RateLimitMiddleware,
    RequestIDMiddleware,
    install_error_handlers,
    install_observability,
)
from app.observability.redaction import REDACTED, is_sensitive_key, redact_data, redact_text
from app.observability.router import compute_trace_summary, get_observability_health, router
from app.observability.tracer import (
    ActiveSpan,
    ActiveTrace,
    Tracer,
    get_current_trace,
    redact_trace_record,
    start_span,
    start_trace,
)

__all__ = [
    "ActiveSpan",
    "ActiveTrace",
    "CorrelationFilter",
    "JsonFormatter",
    "LangfuseClient",
    "LangfuseExportResult",
    "REDACTED",
    "RateLimitMiddleware",
    "RequestIDMiddleware",
    "Tracer",
    "compute_trace_summary",
    "configure_logging",
    "get_current_trace",
    "get_langfuse_client",
    "get_observability_health",
    "get_request_id",
    "get_trace_id",
    "get_user_id",
    "install_error_handlers",
    "install_observability",
    "is_sensitive_key",
    "redact_data",
    "redact_text",
    "redact_trace_record",
    "request_id_var",
    "reset_langfuse_client",
    "reset_request_id",
    "reset_trace_id",
    "reset_user_id",
    "router",
    "set_request_id",
    "set_trace_id",
    "set_user_id",
    "start_span",
    "start_trace",
    "trace_id_var",
    "user_id_var",
]
