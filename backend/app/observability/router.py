"""FastAPI router and health/analytics helpers for AgentForge observability.

Implements the `/api/observability` contract from `docs/API.md`:
- `GET /api/observability/traces` — paginated traces with `TraceFilter` query params
- `GET /api/observability/traces/{trace_id}` — single trace detail (user-isolated)
- `POST /api/observability/traces` — ingest/persist a redacted trace record
- `GET /api/observability/summary` — aggregate KPI metrics (`TraceSummary`)
- `GET /api/observability/health` — Langfuse, database, and uptime status
"""

from __future__ import annotations

import math
import time
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.core.auth import get_current_user
from app.core.database import DuplicateRecordError, get_db
from app.core.schemas import (
    ModelTier,
    PaginatedResponse,
    TraceRecord,
    TraceSummary,
    UserProfile,
    new_id,
    utc_now,
)
from app.observability.langfuse_client import get_langfuse_client
from app.observability.logging import set_user_id
from app.observability.redaction import redact_text
from app.observability.tracer import redact_trace_record

router = APIRouter(prefix="/api/observability", tags=["observability"])

_PROCESS_START_MONOTONIC = time.monotonic()
_MAX_FETCH_LIMIT = 5000


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute a linear-interpolated percentile from a non-empty sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _matches_search(trace: TraceRecord, search: str) -> bool:
    needle = search.strip().lower()
    if not needle:
        return True
    haystacks = [
        trace.id,
        trace.name,
        trace.session_id or "",
        trace.input_summary,
        trace.output_summary,
        trace.provider or "",
        trace.model or "",
    ]
    return any(needle in text.lower() for text in haystacks)


def _row_to_trace(row: dict[str, Any]) -> TraceRecord:
    return TraceRecord.model_validate(row)


async def _load_filtered_traces(
    user_id: str,
    *,
    status_filter: Literal["ok", "error", "running"] | None = None,
    model_tier: ModelTier | None = None,
    session_id: str | None = None,
    search: str | None = None,
) -> list[TraceRecord]:
    db = get_db()
    filters: dict[str, Any] = {}
    if status_filter is not None:
        filters["status"] = status_filter
    if model_tier is not None:
        filters["model_tier"] = model_tier.value
    if session_id:
        filters["session_id"] = session_id

    rows = await db.list(
        "traces",
        user_id,
        filters=filters or None,
        limit=_MAX_FETCH_LIMIT,
        offset=0,
        order_by="created_at",
        descending=True,
    )
    traces = [_row_to_trace(row) for row in rows]
    if search:
        traces = [trace for trace in traces if _matches_search(trace, search)]
    return traces


def compute_trace_summary(traces: list[TraceRecord]) -> TraceSummary:
    """Calculate KPI aggregates (error rate, avg/p95 latency, tokens, cost)."""
    total = len(traces)
    if total == 0:
        return TraceSummary()

    error_count = sum(1 for t in traces if t.status == "error")
    latencies = sorted(float(t.latency_ms) for t in traces)
    avg_latency = sum(latencies) / total
    p95_latency = _percentile(latencies, 95.0)
    total_tokens = sum(int(t.total_tokens) for t in traces)
    total_cost = sum(float(t.cost_usd) for t in traces)

    return TraceSummary(
        total_traces=total,
        error_count=error_count,
        error_rate=round(error_count / total, 4),
        avg_latency_ms=round(avg_latency, 2),
        p95_latency_ms=round(p95_latency, 2),
        total_tokens=total_tokens,
        total_cost_usd=round(total_cost, 6),
    )


async def get_observability_health() -> dict[str, Any]:
    """Return runtime health of observability subsystems without exposing secrets."""
    db = get_db()
    lf = get_langfuse_client()
    langfuse_status = await lf.check_health()

    db_status = "ok"
    db_error: str | None = None
    try:
        # Lightweight read check scoped to a sentinel namespace.
        await db.list("traces", "00000000-0000-0000-0000-000000000000", limit=1)
    except Exception as exc:
        db_status = "degraded"
        db_error = redact_text(str(exc))

    uptime_seconds = round(max(0.0, time.monotonic() - _PROCESS_START_MONOTONIC), 2)
    overall = "ok" if db_status == "ok" else "degraded"

    return {
        "status": overall,
        "uptime_seconds": uptime_seconds,
        "database": {
            "backend": db.name,
            "status": db_status,
            **({"error": db_error} if db_error else {}),
        },
        "langfuse": langfuse_status,
    }


@router.get("/health")
async def observability_health() -> dict[str, Any]:
    """Public subsystem health probe for database, Langfuse, and uptime."""
    return await get_observability_health()


@router.get("/traces", response_model=PaginatedResponse[TraceRecord])
async def list_traces(
    status_filter: Literal["ok", "error", "running"] | None = Query(default=None, alias="status"),
    model_tier: ModelTier | None = Query(default=None),
    session_id: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: UserProfile = Depends(get_current_user),
) -> PaginatedResponse[TraceRecord]:
    """Return paginated traces owned by the authenticated user."""
    set_user_id(current_user.id)
    traces = await _load_filtered_traces(
        current_user.id,
        status_filter=status_filter,
        model_tier=model_tier,
        session_id=session_id,
        search=search,
    )
    total = len(traces)
    page = traces[offset : offset + limit]
    return PaginatedResponse[TraceRecord](
        items=page,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/traces/{trace_id}", response_model=TraceRecord)
async def get_trace(
    trace_id: str,
    current_user: UserProfile = Depends(get_current_user),
) -> TraceRecord:
    """Fetch a single trace owned by the authenticated user."""
    set_user_id(current_user.id)
    db = get_db()
    row = await db.get("traces", current_user.id, trace_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "trace_not_found",
                "message": f"Trace '{trace_id}' was not found.",
            },
        )
    return _row_to_trace(row)


@router.post("/traces", response_model=TraceRecord, status_code=status.HTTP_201_CREATED)
async def create_trace(
    payload: TraceRecord,
    current_user: UserProfile = Depends(get_current_user),
) -> TraceRecord:
    """Persist a redacted trace scoped strictly to the authenticated user."""
    set_user_id(current_user.id)
    now = utc_now()
    clean = redact_trace_record(payload).model_copy(
        update={
            "id": payload.id or new_id(),
            "user_id": current_user.id,
            "updated_at": now,
        }
    )

    db = get_db()
    try:
        stored = await db.insert("traces", current_user.id, clean.model_dump(mode="json"))
    except DuplicateRecordError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "trace_exists",
                "message": str(exc),
            },
        ) from exc

    saved_trace = _row_to_trace(stored)
    lf = get_langfuse_client()
    await lf.export_trace(saved_trace)
    return saved_trace


@router.get("/summary", response_model=TraceSummary)
async def get_trace_summary(
    session_id: str | None = Query(default=None),
    model_tier: ModelTier | None = Query(default=None),
    status_filter: Literal["ok", "error", "running"] | None = Query(default=None, alias="status"),
    search: str | None = Query(default=None),
    current_user: UserProfile = Depends(get_current_user),
) -> TraceSummary:
    """Return aggregate observability KPIs across matching user traces."""
    set_user_id(current_user.id)
    traces = await _load_filtered_traces(
        current_user.id,
        status_filter=status_filter,
        model_tier=model_tier,
        session_id=session_id,
        search=search,
    )
    return compute_trace_summary(traces)
