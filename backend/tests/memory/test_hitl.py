"""Tests for HITL approval lifecycle, risk policies, transitions, and restart resume."""

from __future__ import annotations

import pytest

from app.core.database import InMemoryDatabase
from app.core.schemas import ApprovalActionRequest, ApprovalStatus
from app.memory.hitl import (
    RISK_POLICIES,
    ApprovalNotFoundError,
    HITLManager,
    InvalidApprovalPayloadError,
    InvalidApprovalTransitionError,
    classify_tool_risk,
)


def test_risk_policies_and_tool_classifier() -> None:
    assert "calculator" in RISK_POLICIES
    assert classify_tool_risk("calculator")["risk_level"] == "low"
    assert classify_tool_risk("calculator")["requires_approval"] is False

    assert classify_tool_risk("send_email")["risk_level"] == "high"
    assert classify_tool_risk("send_email")["requires_approval"] is True

    # Unknown tools fail closed
    unknown = classify_tool_risk("custom_external_mutator")
    assert unknown["risk_level"] == "high"
    assert unknown["requires_approval"] is True

    # Destructive args escalate risk level
    escalated = classify_tool_risk("db_read", {"query": "DROP TABLE users;"})
    assert escalated["risk_level"] == "critical"
    assert escalated["requires_approval"] is True


@pytest.mark.asyncio
async def test_hitl_create_approve_reject_edit_and_double_transition() -> None:
    db = InMemoryDatabase()
    manager = HITLManager(db=db)

    # Approve flow
    ap1 = await manager.create_approval(
        user_id="user-a",
        tool_name="send_email",
        tool_args={"to": "ceo@example.com", "subject": "Q4 Report"},
        reason="External communication",
        paused_state={"step_index": 2, "thought": "Waiting to send email"},
        conversation_id="conv-1",
    )
    assert ap1.status == ApprovalStatus.PENDING
    assert ap1.paused_state["risk_level"] == "high"

    approved = await manager.process_action(
        "user-a",
        ap1.id,
        ApprovalActionRequest(action="approve", reviewer_note="Looks accurate."),
    )
    assert approved.status == ApprovalStatus.APPROVED
    assert approved.reviewer_note == "Looks accurate."
    assert approved.resolved_at is not None

    # Double transition MUST fail
    with pytest.raises(InvalidApprovalTransitionError):
        await manager.process_action(
            "user-a",
            ap1.id,
            ApprovalActionRequest(action="reject", reviewer_note="Too late"),
        )

    # Reject flow
    ap2 = await manager.create_approval(
        user_id="user-a",
        tool_name="delete_record",
        tool_args={"table": "leads", "id": "lead-9"},
        reason="Permanent deletion",
        paused_state={"step_index": 1},
        risk_level="critical",
    )
    rejected = await manager.process_action(
        "user-a",
        ap2.id,
        ApprovalActionRequest(action="reject", reviewer_note="Keep lead record."),
    )
    assert rejected.status == ApprovalStatus.REJECTED

    # Edit flow requires edited_args dict
    ap3 = await manager.create_approval(
        user_id="user-a",
        tool_name="send_email_draft",
        tool_args={"to": "all@company.com", "subject": "Draft"},
        paused_state={"step_index": 3, "messages": [{"role": "user", "content": "Send draft"}]},
    )
    with pytest.raises(InvalidApprovalPayloadError):
        await manager.process_action(
            "user-a",
            ap3.id,
            ApprovalActionRequest(action="edit", edited_args=None),
        )

    edited = await manager.process_action(
        "user-a",
        ap3.id,
        ApprovalActionRequest(
            action="edit",
            edited_args={"to": "team@company.com", "subject": "Reviewed Draft"},
            reviewer_note="Narrowed recipient list.",
        ),
    )
    assert edited.status == ApprovalStatus.EDITED
    assert edited.edited_args == {"to": "team@company.com", "subject": "Reviewed Draft"}

    # Simulate server restart with a fresh HITLManager bound to the persisted DB
    restarted_manager = HITLManager(db=db)
    resume_edited = await restarted_manager.load_resumable_state("user-a", ap3.id)
    assert resume_edited["can_resume"] is True
    assert resume_edited["status"] == "edited"
    assert resume_edited["effective_args"] == {"to": "team@company.com", "subject": "Reviewed Draft"}
    assert resume_edited["original_args"] == {"to": "all@company.com", "subject": "Draft"}
    assert resume_edited["paused_state"]["step_index"] == 3

    resume_rejected = await restarted_manager.load_resumable_state("user-a", ap2.id)
    assert resume_rejected["can_resume"] is False
    assert resume_rejected["status"] == "rejected"

    # Cross-user isolation
    assert await restarted_manager.get_approval("user-b", ap1.id) is None
    with pytest.raises(ApprovalNotFoundError):
        await restarted_manager.process_action(
            "user-b",
            ap1.id,
            ApprovalActionRequest(action="approve"),
        )
    with pytest.raises(ApprovalNotFoundError):
        await restarted_manager.load_resumable_state("user-b", ap3.id)
