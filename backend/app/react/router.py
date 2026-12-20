"""FastAPI router exposing ReAct agent execution, streaming, tools, and HITL resume.

Endpoints (all scoped by `Depends(get_current_user)`):
- `GET  /api/agents/tools`                -> `list[ToolDefinition]`
- `POST /api/agents/run`                  -> `AgentRunResponse`
- `POST /api/agents/stream`               -> `text/event-stream` (`SSEEvent` frames)
- `POST /api/agents/resume/{approval_id}` -> `AgentRunResponse`
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.core.auth import get_current_user
from app.core.schemas import (
    AgentRunRequest,
    AgentRunResponse,
    ApprovalActionRequest,
    ToolDefinition,
    UserProfile,
)
from app.react.loop import (
    ApprovalNotFoundError,
    ApprovalStateError,
    resume_run,
    run_agent,
    stream_agent_events,
)
from app.react.streaming import format_sse_event
from app.react.tools import get_tool_registry

router = APIRouter(prefix="/api/agents", tags=["agents"])


@router.get("/tools", response_model=list[ToolDefinition])
async def list_agent_tools(
    user: UserProfile = Depends(get_current_user),
) -> list[ToolDefinition]:
    """Return metadata for every allowlisted tool available to the ReAct agent."""
    _ = user
    return get_tool_registry().list_definitions()


@router.post("/run", response_model=AgentRunResponse)
async def run_agent_endpoint(
    request: AgentRunRequest,
    user: UserProfile = Depends(get_current_user),
) -> AgentRunResponse:
    """Execute a bounded ReAct agent run and return its final response and steps."""
    return await run_agent(request, user)


@router.post("/stream")
async def stream_agent_endpoint(
    request: AgentRunRequest,
    user: UserProfile = Depends(get_current_user),
) -> StreamingResponse:
    """Stream ReAct steps, tool calls, tokens, and HITL pauses over SSE."""

    async def event_generator() -> AsyncIterator[str]:
        async for event in stream_agent_events(request, user):
            yield format_sse_event(event)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/resume/{approval_id}", response_model=AgentRunResponse)
async def resume_agent_endpoint(
    approval_id: str,
    action: ApprovalActionRequest,
    user: UserProfile = Depends(get_current_user),
) -> AgentRunResponse:
    """Resolve a pending HITL approval (`approve`/`reject`/`edit`) and resume the run."""
    try:
        return await resume_run(approval_id, action, user)
    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "approval_not_found", "message": str(exc)},
        ) from exc
    except ApprovalStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "approval_already_resolved", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_approval_action", "message": str(exc)},
        ) from exc
