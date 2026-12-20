"""AgentForge ReAct agent, safe tool registry, SSE streaming, and HITL resume.

Exports the FastAPI `router` mounted at `/api/agents` along with core helpers
for programmatic agent invocation, streaming, and allowlisted tool inspection.
"""

from app.react.loop import (
    ApprovalNotFoundError,
    ApprovalStateError,
    LoopDetector,
    ReActDecision,
    resume_run,
    run_agent,
    stream_agent_events,
)
from app.react.router import router
from app.react.streaming import ALLOWED_SSE_EVENTS, format_sse_event
from app.react.tools import (
    DEFAULT_ALLOWED_TOOLS,
    READABLE_TABLES,
    ToolRegistry,
    build_default_registry,
    get_tool_registry,
    safe_calculate,
)

__all__ = [
    "ALLOWED_SSE_EVENTS",
    "ApprovalNotFoundError",
    "ApprovalStateError",
    "DEFAULT_ALLOWED_TOOLS",
    "LoopDetector",
    "READABLE_TABLES",
    "ReActDecision",
    "ToolRegistry",
    "build_default_registry",
    "format_sse_event",
    "get_tool_registry",
    "resume_run",
    "router",
    "run_agent",
    "safe_calculate",
    "stream_agent_events",
]
