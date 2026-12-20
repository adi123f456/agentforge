"""AgentForge Memory & Human-in-the-Loop (HITL) approvals package.

Exports deterministic 384-dim embeddings, sliding-window short-term conversation
management with auto-summarization, long-term semantic memory with recency-boosted
vector recall, the HITL approval state machine with risk policies, and a combined
FastAPI `router` mounting both `/api/memory` and `/api/approvals`.
"""

from app.memory.embeddings import cosine_similarity, embed_batch, embed_text
from app.memory.hitl import (
    RISK_POLICIES,
    ApprovalNotFoundError,
    HITLManager,
    InvalidApprovalPayloadError,
    InvalidApprovalTransitionError,
    classify_tool_risk,
)
from app.memory.long_term import LongTermMemoryManager, compute_recency_boost
from app.memory.router import approvals_router, memory_router, router
from app.memory.short_term import (
    ShortTermMemoryManager,
    estimate_message_tokens,
    estimate_tokens,
    trim_window,
)

__all__ = [
    "ApprovalNotFoundError",
    "HITLManager",
    "InvalidApprovalPayloadError",
    "InvalidApprovalTransitionError",
    "LongTermMemoryManager",
    "RISK_POLICIES",
    "ShortTermMemoryManager",
    "approvals_router",
    "classify_tool_risk",
    "compute_recency_boost",
    "cosine_similarity",
    "embed_batch",
    "embed_text",
    "estimate_message_tokens",
    "estimate_tokens",
    "memory_router",
    "router",
    "trim_window",
]
