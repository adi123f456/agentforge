"""Server-Sent Events (SSE) framing helpers for live ReAct agent streaming.

Implements the exact wire envelope documented in `docs/API.md`:
    event: <step|tool_call|token|approval_required|done|error>
    id: <optional id>
    data: <single-line JSON payload>

    (blank line terminator)
"""

from __future__ import annotations

import json
from typing import Any

from app.core.schemas import AgentRunResponse, AgentStep, ApprovalRecord, SSEEvent, ToolCallRecord

ALLOWED_SSE_EVENTS: frozenset[str] = frozenset(
    {"step", "tool_call", "token", "approval_required", "done", "error"}
)


def format_sse_event(event: SSEEvent) -> str:
    """Serialize an `SSEEvent` into a compliant SSE text frame."""
    if event.event not in ALLOWED_SSE_EVENTS:
        raise ValueError(
            f"Unsupported SSE event type {event.event!r}. "
            f"Allowed: {sorted(ALLOWED_SSE_EVENTS)}."
        )
    payload = json.dumps(event.data, separators=(",", ":"), default=str)
    lines = [f"event: {event.event}"]
    if event.id is not None:
        lines.append(f"id: {event.id}")
    lines.append(f"data: {payload}")
    return "\n".join(lines) + "\n\n"


def step_event(step: AgentStep, event_id: str | None = None) -> SSEEvent:
    """Build a `step` SSE event from an `AgentStep`."""
    return SSEEvent(
        event="step",
        id=event_id,
        data=step.model_dump(mode="json"),
    )


def tool_call_event(call: ToolCallRecord, *, step_index: int, event_id: str | None = None) -> SSEEvent:
    """Build a `tool_call` SSE event containing args, result, or error."""
    data = call.model_dump(mode="json")
    data["step_index"] = step_index
    return SSEEvent(event="tool_call", id=event_id, data=data)


def token_event(text: str, event_id: str | None = None) -> SSEEvent:
    """Build a `token` SSE event carrying a final-answer text chunk."""
    return SSEEvent(event="token", id=event_id, data={"token": text})


def approval_required_event(
    approval: ApprovalRecord,
    *,
    run_id: str,
    event_id: str | None = None,
) -> SSEEvent:
    """Build an `approval_required` SSE event for HITL pause notifications."""
    return SSEEvent(
        event="approval_required",
        id=event_id,
        data={
            "run_id": run_id,
            "approval_id": approval.id,
            "tool_name": approval.tool_name,
            "tool_args": approval.tool_args,
            "reason": approval.reason,
            "status": approval.status.value,
        },
    )


def done_event(response: AgentRunResponse, event_id: str | None = None) -> SSEEvent:
    """Build a terminal `done` SSE event wrapping the full `AgentRunResponse`."""
    return SSEEvent(event="done", id=event_id, data=response.model_dump(mode="json"))


def error_event(
    code: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
    event_id: str | None = None,
) -> SSEEvent:
    """Build an `error` SSE event following the `ApiError` envelope."""
    return SSEEvent(
        event="error",
        id=event_id,
        data={"code": code, "message": message, "details": details or {}},
    )


def chunk_text_tokens(text: str, max_chunk_chars: int = 24) -> list[str]:
    """Split text on whitespace boundaries into readable chunks for token streaming."""
    if not text:
        return []
    words = text.split(" ")
    chunks: list[str] = []
    current = ""
    for i, word in enumerate(words):
        piece = word if i == 0 else f" {word}"
        if current and len(current) + len(piece) > max_chunk_chars:
            chunks.append(current)
            current = piece
        else:
            current += piece
    if current:
        chunks.append(current)
    return chunks
