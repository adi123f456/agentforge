"""Graceful async Langfuse REST API ingestion client.

Reads strictly `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST`
from `Settings`. When keys are absent, operates as a clean local no-op exporter
returning `exported=False` so startup and request handling never fail in
offline/local environments. Ships trace and span events directly via Langfuse's
`/api/public/ingestion` REST API using async `httpx` (avoiding SDK version
incompatibilities).
"""

from __future__ import annotations

import base64
import logging
import time
from typing import Any
from uuid import uuid4

import httpx
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.schemas import SpanRecord, TraceRecord, utc_now
from app.observability.redaction import redact_data, redact_text

logger = logging.getLogger("agentforge.observability.langfuse")


class LangfuseExportResult(BaseModel):
    """Outcome returned when exporting a trace batch to Langfuse."""

    exported: bool = False
    event_count: int = 0
    status_code: int | None = None
    reason: str | None = None
    error: str | None = None


class LangfuseClient:
    """Async REST exporter for Langfuse traces, spans, and generations."""

    def __init__(
        self,
        *,
        public_key: str = "",
        secret_key: str = "",
        host: str = "https://cloud.langfuse.com",
        timeout_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._public_key = public_key.strip()
        self._secret_key = secret_key.strip()
        self._host = host.strip().rstrip("/")
        self._timeout = timeout_seconds
        self._transport = transport

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> LangfuseClient:
        """Build a client using strictly Langfuse settings from `Settings`."""
        cfg = settings or get_settings()
        return cls(
            public_key=cfg.LANGFUSE_PUBLIC_KEY,
            secret_key=cfg.LANGFUSE_SECRET_KEY,
            host=cfg.LANGFUSE_HOST,
            transport=transport,
        )

    @property
    def enabled(self) -> bool:
        """Return True only when host, public key, and secret key are all set."""
        return bool(self._public_key and self._secret_key and self._host)

    @property
    def host(self) -> str:
        """Configured Langfuse host URL."""
        return self._host

    def _auth_header(self) -> dict[str, str]:
        credentials = f"{self._public_key}:{self._secret_key}".encode("utf-8")
        encoded = base64.b64encode(credentials).decode("ascii")
        return {
            "Authorization": f"Basic {encoded}",
            "Content-Type": "application/json",
        }

    def _build_span_event(self, trace_id: str, span: SpanRecord, ts: str) -> dict[str, Any]:
        input_data = redact_data(span.input_data)
        output_data = redact_data(span.output_data)
        end_iso = span.end_time.isoformat() if span.end_time else ts
        start_iso = span.start_time.isoformat()

        body: dict[str, Any] = {
            "id": span.id,
            "traceId": trace_id,
            "parentObservationId": span.parent_id,
            "name": span.name,
            "startTime": start_iso,
            "endTime": end_iso,
            "input": input_data,
            "output": output_data,
            "level": "ERROR" if span.status == "error" else "DEFAULT",
            "statusMessage": redact_text(span.error) if span.error else None,
            "metadata": {
                "span_type": span.span_type,
                "latency_ms": span.latency_ms,
            },
        }

        if span.span_type == "llm":
            prompt_tokens = int(output_data.get("prompt_tokens", 0) or 0)
            completion_tokens = int(output_data.get("completion_tokens", 0) or 0)
            total_tokens = int(output_data.get("total_tokens", prompt_tokens + completion_tokens) or 0)
            body["model"] = output_data.get("model") or input_data.get("model")
            body["usage"] = {
                "input": prompt_tokens,
                "output": completion_tokens,
                "total": total_tokens,
                "unit": "TOKENS",
            }
            return {
                "id": str(uuid4()),
                "type": "generation-create",
                "timestamp": ts,
                "body": body,
            }

        return {
            "id": str(uuid4()),
            "type": "span-create",
            "timestamp": ts,
            "body": body,
        }

    def build_ingestion_batch(self, trace: TraceRecord) -> dict[str, Any]:
        """Convert a `TraceRecord` into a redacted Langfuse ingestion batch payload."""
        now_iso = utc_now().isoformat()
        trace_event: dict[str, Any] = {
            "id": str(uuid4()),
            "type": "trace-create",
            "timestamp": now_iso,
            "body": {
                "id": trace.id,
                "name": trace.name,
                "userId": trace.user_id,
                "sessionId": trace.session_id,
                "input": redact_text(trace.input_summary),
                "output": redact_text(trace.output_summary),
                "metadata": redact_data(
                    {
                        **trace.metadata,
                        "status": trace.status,
                        "model_tier": trace.model_tier.value if trace.model_tier else None,
                        "provider": trace.provider,
                        "model": trace.model,
                        "prompt_tokens": trace.prompt_tokens,
                        "completion_tokens": trace.completion_tokens,
                        "total_tokens": trace.total_tokens,
                        "cost_usd": trace.cost_usd,
                        "latency_ms": trace.latency_ms,
                    }
                ),
            },
        }
        batch = [trace_event]
        for span in trace.spans:
            batch.append(self._build_span_event(trace.id, span, now_iso))
        return {"batch": batch}

    async def export_trace(self, trace: TraceRecord) -> LangfuseExportResult:
        """Ship a completed trace and its spans to Langfuse, or no-op if disabled."""
        if not self.enabled:
            return LangfuseExportResult(
                exported=False,
                event_count=0,
                reason="langfuse_not_configured",
            )

        payload = self.build_ingestion_batch(trace)
        event_count = len(payload["batch"])
        url = f"{self._host}/api/public/ingestion"

        try:
            async with httpx.AsyncClient(
                timeout=self._timeout,
                transport=self._transport,
            ) as client:
                response = await client.post(url, headers=self._auth_header(), json=payload)
        except httpx.HTTPError as exc:
            err_msg = redact_text(str(exc))
            logger.warning(
                "Langfuse export failed due to network error",
                extra={"trace_id": trace.id, "error": err_msg},
            )
            return LangfuseExportResult(
                exported=False,
                event_count=event_count,
                reason="network_error",
                error=err_msg,
            )
        except Exception as exc:
            err_msg = redact_text(str(exc))
            logger.warning(
                "Langfuse export failed unexpectedly",
                extra={"trace_id": trace.id, "error": err_msg},
            )
            return LangfuseExportResult(
                exported=False,
                event_count=event_count,
                reason="unexpected_error",
                error=err_msg,
            )

        if response.status_code in {200, 201, 202, 207}:
            return LangfuseExportResult(
                exported=True,
                event_count=event_count,
                status_code=response.status_code,
            )

        err_msg = redact_text(response.text[:300])
        logger.warning(
            "Langfuse ingestion returned non-success status",
            extra={
                "trace_id": trace.id,
                "status_code": response.status_code,
                "error": err_msg,
            },
        )
        return LangfuseExportResult(
            exported=False,
            event_count=event_count,
            status_code=response.status_code,
            reason="http_error",
            error=err_msg,
        )

    async def check_health(self) -> dict[str, Any]:
        """Probe Langfuse health without raising when disabled or unreachable."""
        if not self.enabled:
            return {
                "configured": False,
                "status": "disabled",
                "host": self._host,
            }

        url = f"{self._host}/api/public/health"
        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(
                timeout=min(self._timeout, 5.0),
                transport=self._transport,
            ) as client:
                response = await client.get(url, headers=self._auth_header())
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            ok = response.status_code == 200
            return {
                "configured": True,
                "status": "ok" if ok else "degraded",
                "host": self._host,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            }
        except httpx.HTTPError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return {
                "configured": True,
                "status": "unreachable",
                "host": self._host,
                "latency_ms": latency_ms,
                "error": redact_text(str(exc)),
            }


_langfuse_instance: LangfuseClient | None = None


def get_langfuse_client() -> LangfuseClient:
    """Return the singleton `LangfuseClient` initialized from `Settings`."""
    global _langfuse_instance
    if _langfuse_instance is None:
        _langfuse_instance = LangfuseClient.from_settings()
    return _langfuse_instance


def reset_langfuse_client(client: LangfuseClient | None = None) -> None:
    """Reset or inject the singleton `LangfuseClient` (primarily for tests)."""
    global _langfuse_instance
    _langfuse_instance = client
