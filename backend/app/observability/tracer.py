"""Async trace and nested span collector with persistence and secret redaction.

Provides `Tracer`, `ActiveTrace`, `ActiveSpan`, and the convenience async
context managers `start_trace(...)` and `start_span(...)` to instrument LLM
calls, tool invocations, hybrid retrievals, and agent workflows. Every
completed trace automatically captures wall-clock latency (`latency_ms`),
token counts, USD cost, status, error details, and redacted input/output
metadata, then persists the resulting `TraceRecord` to the `traces` table via
`get_db()` and optionally exports it to Langfuse.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from contextvars import ContextVar, Token
from typing import Any, AsyncIterator, Literal

from app.core.database import DatabaseBackend, get_db
from app.core.schemas import ModelTier, SpanRecord, TraceRecord, new_id, utc_now
from app.observability.langfuse_client import (
    LangfuseClient,
    LangfuseExportResult,
    get_langfuse_client,
)
from app.observability.logging import (
    reset_trace_id,
    reset_user_id,
    set_trace_id,
    set_user_id,
)
from app.observability.redaction import redact_data, redact_text

logger = logging.getLogger("agentforge.observability.tracer")

SpanTypeInput = Literal[
    "llm",
    "tool",
    "retrieval",
    "router",
    "guardrail",
    "workflow",
    "agent",
]
SchemaSpanType = Literal["llm", "tool", "retrieval", "router", "guardrail", "workflow"]

_VALID_SCHEMA_SPAN_TYPES: frozenset[str] = frozenset(
    {"llm", "tool", "retrieval", "router", "guardrail", "workflow"}
)

_current_trace_var: ContextVar[ActiveTrace | None] = ContextVar(
    "agentforge_active_trace", default=None
)
_current_span_stack_var: ContextVar[tuple[str, ...]] = ContextVar(
    "agentforge_span_stack", default=()
)


def _normalize_span_type(span_type: str) -> tuple[SchemaSpanType, str | None]:
    """Map caller span_type to the strict `SpanRecord.span_type` literal."""
    lowered = span_type.strip().lower()
    if lowered in _VALID_SCHEMA_SPAN_TYPES:
        return lowered, None  # type: ignore[return-value]
    return "workflow", lowered


def _to_summary(value: Any, max_len: int = 500) -> str:
    """Convert an input/output value to a redacted, length-bounded summary."""
    if value is None:
        return ""
    if isinstance(value, str):
        text = redact_text(value)
    else:
        text = redact_text(str(redact_data(value)))
    return text if len(text) <= max_len else f"{text[: max_len - 3]}..."


def get_current_trace() -> ActiveTrace | None:
    """Return the active trace in the current async context, if any."""
    return _current_trace_var.get()


class ActiveSpan:
    """Mutable handle for an in-flight nested observability span."""

    def __init__(
        self,
        *,
        name: str,
        span_type: SpanTypeInput = "llm",
        parent_id: str | None = None,
        input_data: dict[str, Any] | None = None,
    ) -> None:
        schema_type, original_type = _normalize_span_type(span_type)
        output_init: dict[str, Any] = {}
        if original_type is not None:
            output_init["original_span_type"] = original_type

        self.record = SpanRecord(
            id=new_id(),
            parent_id=parent_id,
            name=name,
            span_type=schema_type,
            status="ok",
            start_time=utc_now(),
            input_data=redact_data(input_data or {}),
            output_data=output_init,
        )
        self._start_perf = time.perf_counter()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.cost_usd = 0.0
        self.model: str | None = None
        self.provider: str | None = None
        self.model_tier: ModelTier | None = None
        self._finished = False

    def set_input(self, data: dict[str, Any]) -> None:
        """Merge redacted input metadata into the span."""
        self.record.input_data.update(redact_data(data))

    def set_output(self, data: dict[str, Any]) -> None:
        """Merge redacted output metadata into the span."""
        self.record.output_data.update(redact_data(data))

    def set_usage(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        cost_usd: float = 0.0,
        model: str | None = None,
        provider: str | None = None,
        model_tier: ModelTier | str | None = None,
    ) -> None:
        """Record token usage, cost, and model attribution on the span."""
        self.prompt_tokens = max(0, int(prompt_tokens))
        self.completion_tokens = max(0, int(completion_tokens))
        self.total_tokens = (
            max(0, int(total_tokens))
            if total_tokens is not None
            else self.prompt_tokens + self.completion_tokens
        )
        self.cost_usd = max(0.0, float(cost_usd))

        usage_payload: dict[str, Any] = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 8),
        }
        if model is not None:
            self.model = model
            usage_payload["model"] = model
        if provider is not None:
            self.provider = provider
            usage_payload["provider"] = provider
        if model_tier is not None:
            resolved_tier = (
                model_tier if isinstance(model_tier, ModelTier) else ModelTier(str(model_tier))
            )
            self.model_tier = resolved_tier
            usage_payload["model_tier"] = resolved_tier.value

        self.record.output_data.update(usage_payload)

    def record_error(self, error: BaseException | str) -> None:
        """Mark the span as failed with a redacted error description."""
        self.record.status = "error"
        self.record.error = redact_text(str(error))

    def finish(self) -> SpanRecord:
        """Finalize end timestamp and latency (idempotent)."""
        if not self._finished:
            self.record.end_time = utc_now()
            self.record.latency_ms = round(
                max(0.0, (time.perf_counter() - self._start_perf) * 1000.0), 3
            )
            self.record.input_data = redact_data(self.record.input_data)
            self.record.output_data = redact_data(self.record.output_data)
            if self.record.error:
                self.record.error = redact_text(self.record.error)
            self._finished = True
        return self.record


class ActiveTrace:
    """Mutable handle for an in-flight observability trace."""

    def __init__(
        self,
        *,
        name: str,
        user_id: str,
        session_id: str | None = None,
        input_summary: Any = "",
        model_tier: ModelTier | None = None,
        provider: str | None = None,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> None:
        self.record = TraceRecord(
            id=trace_id or new_id(),
            user_id=user_id,
            name=name,
            session_id=session_id,
            input_summary=_to_summary(input_summary),
            status="running",
            model_tier=model_tier,
            provider=provider,
            model=model,
            metadata=redact_data(metadata or {}),
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        self._start_perf = time.perf_counter()
        self._spans: list[ActiveSpan] = []
        self._explicit_usage = False
        self._has_error = False
        self.persisted = False
        self.langfuse_result: LangfuseExportResult | None = None

    def set_input(self, value: Any) -> None:
        """Set or replace the redacted trace input summary."""
        self.record.input_summary = _to_summary(value)

    def set_output(self, value: Any) -> None:
        """Set or replace the redacted trace output summary."""
        self.record.output_summary = _to_summary(value)

    def add_metadata(self, data: dict[str, Any]) -> None:
        """Merge redacted key/value metadata into the trace."""
        self.record.metadata.update(redact_data(data))

    def set_usage(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        cost_usd: float = 0.0,
        model: str | None = None,
        provider: str | None = None,
        model_tier: ModelTier | str | None = None,
    ) -> None:
        """Set authoritative trace-level token usage, cost, and model fields."""
        self._explicit_usage = True
        self.record.prompt_tokens = max(0, int(prompt_tokens))
        self.record.completion_tokens = max(0, int(completion_tokens))
        self.record.total_tokens = (
            max(0, int(total_tokens))
            if total_tokens is not None
            else self.record.prompt_tokens + self.record.completion_tokens
        )
        self.record.cost_usd = max(0.0, float(cost_usd))
        if model is not None:
            self.record.model = model
        if provider is not None:
            self.record.provider = provider
        if model_tier is not None:
            self.record.model_tier = (
                model_tier if isinstance(model_tier, ModelTier) else ModelTier(str(model_tier))
            )

    def record_error(self, error: BaseException | str) -> None:
        """Mark the trace as errored and attach a redacted error message."""
        self._has_error = True
        self.record.status = "error"
        self.record.metadata["error"] = redact_text(str(error))

    @asynccontextmanager
    async def start_span(
        self,
        name: str,
        span_type: SpanTypeInput = "llm",
        *,
        input_data: dict[str, Any] | None = None,
        parent_id: str | None = None,
    ) -> AsyncIterator[ActiveSpan]:
        """Async context manager recording a nested span under this trace."""
        stack = _current_span_stack_var.get()
        resolved_parent = parent_id if parent_id is not None else (stack[-1] if stack else None)
        span = ActiveSpan(
            name=name,
            span_type=span_type,
            parent_id=resolved_parent,
            input_data=input_data,
        )
        self._spans.append(span)
        stack_token = _current_span_stack_var.set((*stack, span.record.id))
        try:
            yield span
        except BaseException as exc:
            span.record_error(exc)
            raise
        finally:
            _current_span_stack_var.reset(stack_token)
            span.finish()

    def finalize(self) -> TraceRecord:
        """Compute final duration, aggregate span metrics, and redact fields."""
        for span in self._spans:
            span.finish()

        self.record.spans = [span.record for span in self._spans]
        self.record.latency_ms = round(
            max(0.0, (time.perf_counter() - self._start_perf) * 1000.0), 3
        )
        self.record.updated_at = utc_now()

        if not self._explicit_usage and self._spans:
            prompt_sum = sum(s.prompt_tokens for s in self._spans)
            completion_sum = sum(s.completion_tokens for s in self._spans)
            total_sum = sum(s.total_tokens for s in self._spans)
            cost_sum = sum(s.cost_usd for s in self._spans)
            self.record.prompt_tokens = prompt_sum
            self.record.completion_tokens = completion_sum
            self.record.total_tokens = total_sum or (prompt_sum + completion_sum)
            self.record.cost_usd = round(cost_sum, 8)

        for span in reversed(self._spans):
            if self.record.model is None and span.model:
                self.record.model = span.model
            if self.record.provider is None and span.provider:
                self.record.provider = span.provider
            if self.record.model_tier is None and span.model_tier:
                self.record.model_tier = span.model_tier

        self.record.input_summary = redact_text(self.record.input_summary)
        self.record.output_summary = redact_text(self.record.output_summary)
        self.record.metadata = redact_data(self.record.metadata)

        if self._has_error or any(s.status == "error" for s in self.record.spans):
            self.record.status = "error" if self._has_error else self.record.status
        if self.record.status == "running":
            self.record.status = "ok"
        return self.record


def redact_trace_record(trace: TraceRecord) -> TraceRecord:
    """Return a copy of `TraceRecord` with all text/metadata fields redacted."""
    redacted_spans = [
        span.model_copy(
            update={
                "input_data": redact_data(span.input_data),
                "output_data": redact_data(span.output_data),
                "error": redact_text(span.error) if span.error else None,
            }
        )
        for span in trace.spans
    ]
    return trace.model_copy(
        update={
            "input_summary": redact_text(trace.input_summary),
            "output_summary": redact_text(trace.output_summary),
            "metadata": redact_data(trace.metadata),
            "spans": redacted_spans,
        }
    )


class Tracer:
    """Reusable async trace collector backed by `DatabaseBackend` and Langfuse.

    Can be used either as a factory (`async with tracer.start_trace(...) as t:`)
    or directly as an async context manager when initialized with trace fields.
    """

    def __init__(
        self,
        name: str | None = None,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        input_summary: Any = "",
        model_tier: ModelTier | None = None,
        provider: str | None = None,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
        db: DatabaseBackend | None = None,
        langfuse: LangfuseClient | None = None,
        persist: bool = True,
        export_to_langfuse: bool = True,
    ) -> None:
        self._default_name = name
        self._default_user_id = user_id
        self._default_session_id = session_id
        self._default_input = input_summary
        self._default_tier = model_tier
        self._default_provider = provider
        self._default_model = model
        self._default_metadata = metadata
        self._db = db
        self._langfuse = langfuse
        self._persist = persist
        self._export_to_langfuse = export_to_langfuse
        self._active_ctx: Any = None

    @asynccontextmanager
    async def start_trace(
        self,
        name: str,
        *,
        user_id: str,
        session_id: str | None = None,
        input_summary: Any = "",
        model_tier: ModelTier | None = None,
        provider: str | None = None,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
        trace_id: str | None = None,
        persist: bool | None = None,
        export_to_langfuse: bool | None = None,
    ) -> AsyncIterator[ActiveTrace]:
        """Run an instrumented async block, persisting the trace on exit."""
        active = ActiveTrace(
            name=name,
            user_id=user_id,
            session_id=session_id,
            input_summary=input_summary,
            model_tier=model_tier,
            provider=provider,
            model=model,
            metadata=metadata,
            trace_id=trace_id,
        )
        trace_token: Token[ActiveTrace | None] = _current_trace_var.set(active)
        trace_id_token = set_trace_id(active.record.id)
        user_id_token = set_user_id(user_id)
        stack_token = _current_span_stack_var.set(())

        try:
            yield active
        except BaseException as exc:
            active.record_error(exc)
            raise
        finally:
            _current_span_stack_var.reset(stack_token)
            _current_trace_var.reset(trace_token)
            record = active.finalize()

            should_persist = self._persist if persist is None else persist
            if should_persist:
                db_backend = self._db or get_db()
                try:
                    await db_backend.insert(
                        "traces",
                        record.user_id,
                        record.model_dump(mode="json"),
                    )
                    active.persisted = True
                except Exception as exc:
                    logger.warning(
                        "Failed to persist trace record",
                        extra={"trace_id": record.id, "error": redact_text(str(exc))},
                    )

            should_export = (
                self._export_to_langfuse if export_to_langfuse is None else export_to_langfuse
            )
            if should_export:
                lf_client = self._langfuse or get_langfuse_client()
                active.langfuse_result = await lf_client.export_trace(record)

            logger.info(
                "Trace completed",
                extra={
                    "trace_name": record.name,
                    "status": record.status,
                    "latency_ms": record.latency_ms,
                    "total_tokens": record.total_tokens,
                    "cost_usd": record.cost_usd,
                    "span_count": len(record.spans),
                    "persisted": active.persisted,
                },
            )
            reset_user_id(user_id_token)
            reset_trace_id(trace_id_token)

    async def __aenter__(self) -> ActiveTrace:
        if not self._default_name or not self._default_user_id:
            raise ValueError("Tracer direct context usage requires `name` and `user_id`.")
        self._active_ctx = self.start_trace(
            self._default_name,
            user_id=self._default_user_id,
            session_id=self._default_session_id,
            input_summary=self._default_input,
            model_tier=self._default_tier,
            provider=self._default_provider,
            model=self._default_model,
            metadata=self._default_metadata,
        )
        return await self._active_ctx.__aenter__()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self._active_ctx is None:
            return False
        return bool(await self._active_ctx.__aexit__(exc_type, exc, tb))


_default_tracer = Tracer()


@asynccontextmanager
async def start_trace(
    name: str,
    *,
    user_id: str,
    session_id: str | None = None,
    input_summary: Any = "",
    model_tier: ModelTier | None = None,
    provider: str | None = None,
    model: str | None = None,
    metadata: dict[str, Any] | None = None,
    trace_id: str | None = None,
    db: DatabaseBackend | None = None,
    langfuse: LangfuseClient | None = None,
    persist: bool = True,
    export_to_langfuse: bool = True,
) -> AsyncIterator[ActiveTrace]:
    """Convenience async context manager for creating and persisting a trace."""
    tracer = (
        Tracer(
            db=db,
            langfuse=langfuse,
            persist=persist,
            export_to_langfuse=export_to_langfuse,
        )
        if db is not None or langfuse is not None or not persist or not export_to_langfuse
        else _default_tracer
    )
    async with tracer.start_trace(
        name,
        user_id=user_id,
        session_id=session_id,
        input_summary=input_summary,
        model_tier=model_tier,
        provider=provider,
        model=model,
        metadata=metadata,
        trace_id=trace_id,
        persist=persist,
        export_to_langfuse=export_to_langfuse,
    ) as active:
        yield active


@asynccontextmanager
async def start_span(
    name: str,
    span_type: SpanTypeInput = "llm",
    *,
    input_data: dict[str, Any] | None = None,
    parent_id: str | None = None,
) -> AsyncIterator[ActiveSpan]:
    """Start a span attached to the current active trace (or standalone if none)."""
    active_trace = _current_trace_var.get()
    if active_trace is not None:
        async with active_trace.start_span(
            name,
            span_type=span_type,
            input_data=input_data,
            parent_id=parent_id,
        ) as span:
            yield span
        return

    standalone = ActiveSpan(
        name=name,
        span_type=span_type,
        parent_id=parent_id,
        input_data=input_data,
    )
    try:
        yield standalone
    except BaseException as exc:
        standalone.record_error(exc)
        raise
    finally:
        standalone.finish()
