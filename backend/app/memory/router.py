"""FastAPI routers for Memory (`/api/memory`) and HITL Approvals (`/api/approvals`).

Implements every endpoint documented in `docs/API.md` with strict per-user
isolation via `Depends(get_current_user)` and standardized `ApiError` responses.
Both domain routers are mounted onto the combined exported `router` so Stage 2
integration can attach them with a single `app.include_router(memory_router)`.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field

from app.core.auth import get_current_user
from app.core.schemas import (
    ApprovalActionRequest,
    ApprovalRecord,
    ApprovalStatus,
    ConversationRecord,
    MemoryCreateRequest,
    MemoryItem,
    MemoryQueryRequest,
    MemoryQueryResponse,
    MemoryType,
    ModelTier,
    PaginatedResponse,
    UserProfile,
)
from app.memory.hitl import (
    ApprovalNotFoundError,
    HITLManager,
    InvalidApprovalPayloadError,
    InvalidApprovalTransitionError,
)
from app.memory.long_term import LongTermMemoryManager
from app.memory.short_term import ShortTermMemoryManager

memory_router = APIRouter(prefix="/api/memory", tags=["memory"])
approvals_router = APIRouter(prefix="/api/approvals", tags=["approvals"])


class ConversationCreateRequest(BaseModel):
    """Payload for creating a new persistent conversation thread."""

    title: str | None = Field(default=None, max_length=200)
    model_tier: ModelTier = ModelTier.SMALL


def _api_error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message, "details": {}},
    )


def get_short_term_manager() -> ShortTermMemoryManager:
    """FastAPI dependency returning a `ShortTermMemoryManager` bound to active DB."""
    return ShortTermMemoryManager()


def get_long_term_manager() -> LongTermMemoryManager:
    """FastAPI dependency returning a `LongTermMemoryManager` bound to active DB."""
    return LongTermMemoryManager()


def get_hitl_manager() -> HITLManager:
    """FastAPI dependency returning a `HITLManager` bound to active DB."""
    return HITLManager()


# ============================================================================
# Memory Endpoints (`/api/memory`)
# ============================================================================


@memory_router.get("/conversations", response_model=PaginatedResponse[ConversationRecord])
async def list_conversations(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: UserProfile = Depends(get_current_user),
    manager: ShortTermMemoryManager = Depends(get_short_term_manager),
) -> PaginatedResponse[ConversationRecord]:
    """List conversations belonging to the authenticated user."""
    return await manager.list_conversations(user.id, limit=limit, offset=offset)


@memory_router.post(
    "/conversations",
    response_model=ConversationRecord,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    payload: ConversationCreateRequest,
    user: UserProfile = Depends(get_current_user),
    manager: ShortTermMemoryManager = Depends(get_short_term_manager),
) -> ConversationRecord:
    """Create a new persistent conversation thread."""
    return await manager.create_conversation(
        user.id,
        title=payload.title or "New Conversation",
        model_tier=payload.model_tier,
    )


@memory_router.get("/conversations/{conversation_id}", response_model=ConversationRecord)
async def get_conversation(
    conversation_id: str,
    user: UserProfile = Depends(get_current_user),
    manager: ShortTermMemoryManager = Depends(get_short_term_manager),
) -> ConversationRecord:
    """Retrieve a single conversation strictly scoped to the authenticated user."""
    record = await manager.get_conversation(user.id, conversation_id)
    if record is None:
        raise _api_error(
            status.HTTP_404_NOT_FOUND,
            "conversation_not_found",
            f"Conversation '{conversation_id}' was not found.",
        )
    return record


@memory_router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def delete_conversation(
    conversation_id: str,
    user: UserProfile = Depends(get_current_user),
    manager: ShortTermMemoryManager = Depends(get_short_term_manager),
) -> Response:
    """Delete a conversation belonging to the authenticated user."""
    deleted = await manager.delete_conversation(user.id, conversation_id)
    if not deleted:
        raise _api_error(
            status.HTTP_404_NOT_FOUND,
            "conversation_not_found",
            f"Conversation '{conversation_id}' was not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@memory_router.get("/items", response_model=PaginatedResponse[MemoryItem])
async def list_memories(
    memory_type: MemoryType | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: UserProfile = Depends(get_current_user),
    manager: LongTermMemoryManager = Depends(get_long_term_manager),
) -> PaginatedResponse[MemoryItem]:
    """List stored memories owned by the authenticated user."""
    return await manager.list_memories(
        user.id,
        memory_type=memory_type,
        limit=limit,
        offset=offset,
    )


@memory_router.post(
    "/items",
    response_model=MemoryItem,
    status_code=status.HTTP_201_CREATED,
)
async def create_memory_item(
    payload: MemoryCreateRequest,
    user: UserProfile = Depends(get_current_user),
    manager: LongTermMemoryManager = Depends(get_long_term_manager),
) -> MemoryItem:
    """Store a new embedded semantic memory item for the authenticated user."""
    try:
        return await manager.remember(user.id, payload)
    except ValueError as exc:
        raise _api_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_memory", str(exc)) from exc


@memory_router.post("/search", response_model=MemoryQueryResponse)
async def search_memories(
    payload: MemoryQueryRequest,
    user: UserProfile = Depends(get_current_user),
    manager: LongTermMemoryManager = Depends(get_long_term_manager),
) -> MemoryQueryResponse:
    """Perform vector similarity + recency search across the user's memories."""
    return await manager.recall(user.id, payload)


@memory_router.delete(
    "/items/{memory_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def delete_memory_item(
    memory_id: str,
    user: UserProfile = Depends(get_current_user),
    manager: LongTermMemoryManager = Depends(get_long_term_manager),
) -> Response:
    """Forget (delete) a memory owned by the authenticated user."""
    deleted = await manager.forget(user.id, memory_id)
    if not deleted:
        raise _api_error(
            status.HTTP_404_NOT_FOUND,
            "memory_not_found",
            f"Memory '{memory_id}' was not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ============================================================================
# HITL Approval Endpoints (`/api/approvals`)
# ============================================================================


@approvals_router.get("", response_model=PaginatedResponse[ApprovalRecord])
@approvals_router.get("/", response_model=PaginatedResponse[ApprovalRecord], include_in_schema=False)
async def list_approvals(
    approval_status: ApprovalStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: UserProfile = Depends(get_current_user),
    manager: HITLManager = Depends(get_hitl_manager),
) -> PaginatedResponse[ApprovalRecord]:
    """List HITL approval records owned by the authenticated user."""
    return await manager.list_approvals(
        user.id,
        status=approval_status,
        limit=limit,
        offset=offset,
    )


@approvals_router.get("/{approval_id}", response_model=ApprovalRecord)
async def get_approval(
    approval_id: str,
    user: UserProfile = Depends(get_current_user),
    manager: HITLManager = Depends(get_hitl_manager),
) -> ApprovalRecord:
    """Retrieve a single HITL approval record belonging to the authenticated user."""
    record = await manager.get_approval(user.id, approval_id)
    if record is None:
        raise _api_error(
            status.HTTP_404_NOT_FOUND,
            "approval_not_found",
            f"Approval '{approval_id}' was not found.",
        )
    return record


@approvals_router.post("/{approval_id}/action", response_model=ApprovalRecord)
async def act_on_approval(
    approval_id: str,
    payload: ApprovalActionRequest,
    user: UserProfile = Depends(get_current_user),
    manager: HITLManager = Depends(get_hitl_manager),
) -> ApprovalRecord:
    """Approve, reject, or edit arguments for a pending HITL approval."""
    try:
        return await manager.process_action(user.id, approval_id, payload)
    except ApprovalNotFoundError as exc:
        raise _api_error(status.HTTP_404_NOT_FOUND, "approval_not_found", str(exc)) from exc
    except InvalidApprovalTransitionError as exc:
        raise _api_error(status.HTTP_409_CONFLICT, "invalid_transition", str(exc)) from exc
    except InvalidApprovalPayloadError as exc:
        raise _api_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_action", str(exc)) from exc


router = APIRouter()
router.include_router(memory_router)
router.include_router(approvals_router)
