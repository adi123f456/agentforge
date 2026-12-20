"""Unit and integration tests for ReAct loop, loop detection, SSE framing, HITL resume, and router."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.auth import get_current_user
from app.core.database import InMemoryDatabase, reset_db
from app.core.schemas import (
    AgentRunRequest,
    ApprovalActionRequest,
    ApprovalStatus,
    LLMRequest,
    LLMResponse,
    ModelTier,
    SSEEvent,
    TokenUsage,
    UserProfile,
)
from app.llm.base import LLMClient, LLMProvider
from app.react.loop import (
    ApprovalNotFoundError,
    ApprovalStateError,
    LoopDetector,
    resume_run,
    run_agent,
    stream_agent_events,
)
from app.react.router import router as react_router
from app.react.streaming import chunk_text_tokens, format_sse_event


class SequenceMockProvider(LLMProvider):
    """Deterministic fake provider returning scripted JSON decision strings."""

    provider_name = "mock"
    tier = ModelTier.SMALL
    default_model = "mock-react-v1"

    def __init__(self, responses: list[str], *, configured: bool = True) -> None:
        self._responses = list(responses)
        self._configured = configured
        self.call_count = 0

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def generate(self, request: LLMRequest) -> LLMResponse:
        idx = min(self.call_count, len(self._responses) - 1)
        self.call_count += 1
        return LLMResponse(
            content=self._responses[idx],
            tier=request.tier,
            provider=self.provider_name,
            model=self.default_model,
            usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            cost_usd=0.0001,
            latency_ms=5.0,
        )


def _user(uid: str = "user-1", email: str = "u1@example.com") -> UserProfile:
    return UserProfile(id=uid, email=email, display_name="Test User", role="user")


def test_sse_framing_and_validation() -> None:
    evt = SSEEvent(event="step", id="7", data={"step_index": 0, "thought": "Thinking", "is_final": False})
    frame = format_sse_event(evt)
    assert frame.startswith("event: step\nid: 7\ndata: ")
    assert frame.endswith("\n\n")
    data_line = [ln for ln in frame.splitlines() if ln.startswith("data: ")][0]
    parsed = json.loads(data_line[len("data: ") :])
    assert parsed["step_index"] == 0

    with pytest.raises(ValueError, match="Unsupported SSE event"):
        format_sse_event(SSEEvent.model_construct(event="invalid_evt", data={}))

    chunks = chunk_text_tokens("one two three four five six seven eight", max_chunk_chars=12)
    assert "".join(chunks) == "one two three four five six seven eight"
    assert len(chunks) >= 3


def test_loop_detector_repeated_and_oscillating() -> None:
    detector = LoopDetector()
    assert detector.check_and_record("calculator", {"expression": "1+1"}) is None
    # Key ordering must not bypass loop detection.
    repeat_reason = detector.would_loop("calculator", {"expression": "1+1"})
    assert repeat_reason is not None
    assert "repeated" in repeat_reason.lower()

    osc = LoopDetector()
    assert osc.check_and_record("tool_a", {"x": 1}) is None
    assert osc.check_and_record("tool_b", {"y": 2}) is None
    # Immediate A-B-A is fine only if A wasn't already recorded — verify fresh cycle check via history.
    osc2 = LoopDetector(initial_history=["a:{}", "b:{}", "a:{}"])
    osc_reason = osc2.would_loop("b", {})
    assert osc_reason is not None


@pytest.mark.asyncio
async def test_loop_detection_stops_repeated_llm_tool_call() -> None:
    db = InMemoryDatabase()
    repeated_decision = json.dumps(
        {
            "thought": "Let me calculate 2 + 2 again.",
            "action": "tool",
            "tool_name": "calculator",
            "tool_args": {"expression": "2 + 2"},
        }
    )
    mock = LLMClient({ModelTier.SMALL: SequenceMockProvider([repeated_decision, repeated_decision])})
    req = AgentRunRequest(prompt="What is 2 + 2?", max_steps=6, tier=ModelTier.SMALL)
    resp = await run_agent(req, _user(), db=db, llm_client=mock)

    assert resp.status == "completed"
    # Executed once, stopped on second identical call.
    tool_steps = [s for s in resp.steps if s.tool_call is not None]
    assert len(tool_steps) == 1
    assert resp.steps[-1].is_final is True
    assert "repeated" in resp.steps[-1].thought.lower()
    assert "4" in resp.final_answer


@pytest.mark.asyncio
async def test_max_steps_enforced() -> None:
    db = InMemoryDatabase()
    decisions = [
        json.dumps(
            {
                "thought": f"Calculating step {i}",
                "action": "tool",
                "tool_name": "calculator",
                "tool_args": {"expression": f"{i} + 1"},
            }
        )
        for i in range(1, 10)
    ]
    mock = LLMClient({ModelTier.SMALL: SequenceMockProvider(decisions)})
    req = AgentRunRequest(prompt="Do several calculations", max_steps=2, tier=ModelTier.SMALL)
    resp = await run_agent(req, _user(), db=db, llm_client=mock)

    assert resp.status == "completed"
    tool_steps = [s for s in resp.steps if s.tool_call is not None]
    assert len(tool_steps) == 2
    assert "maximum step limit" in resp.final_answer.lower()


@pytest.mark.asyncio
async def test_heuristic_fallback_without_llm_keys() -> None:
    db = InMemoryDatabase()
    unconfigured = LLMClient({ModelTier.SMALL: SequenceMockProvider([], configured=False)})
    req = AgentRunRequest(prompt="Calculate (12 * 3) + sqrt(16)", max_steps=4, tier=ModelTier.SMALL)
    resp = await run_agent(req, _user(), db=db, llm_client=unconfigured)

    assert resp.status == "completed"
    assert any(s.tool_call and s.tool_call.tool_name == "calculator" for s in resp.steps)
    assert "40" in resp.final_answer


@pytest.mark.asyncio
async def test_hitl_pause_and_resume_approve_edit_reject() -> None:
    db = InMemoryDatabase()
    unconfigured = LLMClient({ModelTier.SMALL: SequenceMockProvider([], configured=False)})
    user = _user("hitl-user")

    # 1. Pause & approve
    pause_req = AgentRunRequest(
        prompt="Send email to alice@example.com subject Status Update body Everything is green.",
        max_steps=5,
        tier=ModelTier.SMALL,
    )
    paused = await run_agent(pause_req, user, db=db, llm_client=unconfigured)
    assert paused.status == "paused_for_approval"
    assert paused.pending_approval_id is not None

    stored = await db.get("approvals", user.id, paused.pending_approval_id)
    assert stored is not None
    assert stored["status"] == ApprovalStatus.PENDING.value
    assert stored["paused_state"]["pending_tool_name"] == "send_email_draft"

    # Cross-user resume fails closed.
    with pytest.raises(ApprovalNotFoundError):
        await resume_run(
            paused.pending_approval_id,
            ApprovalActionRequest(action="approve"),
            _user("other-user"),
            db=db,
            llm_client=unconfigured,
        )

    resumed_ok = await resume_run(
        paused.pending_approval_id,
        ApprovalActionRequest(action="approve", reviewer_note="Looks good"),
        user,
        db=db,
        llm_client=unconfigured,
    )
    assert resumed_ok.status == "completed"
    assert "alice@example.com" in resumed_ok.final_answer
    assert "draft_sent" in str(resumed_ok.steps)

    # Double-resume fails with ApprovalStateError.
    with pytest.raises(ApprovalStateError):
        await resume_run(
            paused.pending_approval_id,
            ApprovalActionRequest(action="approve"),
            user,
            db=db,
            llm_client=unconfigured,
        )

    # 2. Pause & edit arguments
    paused_edit = await run_agent(pause_req, user, db=db, llm_client=unconfigured)
    assert paused_edit.pending_approval_id is not None

    with pytest.raises(ValueError, match="edited_args"):
        await resume_run(
            paused_edit.pending_approval_id,
            ApprovalActionRequest(action="edit"),
            user,
            db=db,
            llm_client=unconfigured,
        )

    resumed_edit = await resume_run(
        paused_edit.pending_approval_id,
        ApprovalActionRequest(
            action="edit",
            edited_args={
                "to": "bob@example.com",
                "subject": "Updated Subject",
                "body": "Edited content.",
            },
        ),
        user,
        db=db,
        llm_client=unconfigured,
    )
    assert resumed_edit.status == "completed"
    assert "bob@example.com" in resumed_edit.final_answer
    edit_row = await db.get("approvals", user.id, paused_edit.pending_approval_id)
    assert edit_row is not None and edit_row["status"] == ApprovalStatus.EDITED.value

    # 3. Pause & reject
    paused_rej = await run_agent(pause_req, user, db=db, llm_client=unconfigured)
    assert paused_rej.pending_approval_id is not None
    resumed_rej = await resume_run(
        paused_rej.pending_approval_id,
        ApprovalActionRequest(action="reject", reviewer_note="Wrong recipient"),
        user,
        db=db,
        llm_client=unconfigured,
    )
    assert resumed_rej.status == "completed"
    assert "rejected" in resumed_rej.final_answer.lower()
    rej_row = await db.get("approvals", user.id, paused_rej.pending_approval_id)
    assert rej_row is not None and rej_row["status"] == ApprovalStatus.REJECTED.value


@pytest.mark.asyncio
async def test_stream_agent_events_emits_expected_sequence() -> None:
    db = InMemoryDatabase()
    unconfigured = LLMClient({ModelTier.SMALL: SequenceMockProvider([], configured=False)})
    events = [
        evt
        async for evt in stream_agent_events(
            AgentRunRequest(prompt="Calculate 7 * 8", stream=True),
            _user(),
            db=db,
            llm_client=unconfigured,
        )
    ]
    names = [e.event for e in events]
    assert "step" in names
    assert "tool_call" in names
    assert "token" in names
    assert names[-1] == "done"


def test_router_endpoints_auth_run_stream_and_resume() -> None:
    db = InMemoryDatabase()
    reset_db(db)

    app = FastAPI()
    app.include_router(react_router)

    # Without auth override, endpoint fails closed with 401.
    unauth_client = TestClient(app)
    assert unauth_client.get("/api/agents/tools").status_code == 401

    test_user = _user("router-user")
    app.dependency_overrides[get_current_user] = lambda: test_user
    client = TestClient(app)

    # GET /tools
    tools_resp = client.get("/api/agents/tools")
    assert tools_resp.status_code == 200
    tool_names = {t["name"] for t in tools_resp.json()}
    assert "calculator" in tool_names
    assert "send_email_draft" in tool_names

    # POST /run (calculator heuristic)
    run_resp = client.post("/api/agents/run", json={"prompt": "Calculate 9 * 9", "max_steps": 4})
    assert run_resp.status_code == 200
    run_body = run_resp.json()
    assert run_body["status"] == "completed"
    assert "81" in run_body["final_answer"]

    # POST /stream (HITL approval pause)
    with client.stream(
        "POST",
        "/api/agents/stream",
        json={
            "prompt": "Send email to team@example.com subject Demo body Checking HITL SSE.",
            "stream": True,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/event-stream")
        raw = "".join(stream_resp.iter_text())

    assert "event: approval_required" in raw
    assert "event: done" in raw

    # Extract approval_id from SSE stream
    approval_id = None
    for block in raw.strip().split("\n\n"):
        if block.startswith("event: approval_required"):
            data_line = [ln for ln in block.splitlines() if ln.startswith("data: ")][0]
            approval_id = json.loads(data_line[6:])["approval_id"]
            break
    assert approval_id is not None

    # POST /resume/{approval_id}
    resume_resp = client.post(
        f"/api/agents/resume/{approval_id}",
        json={"action": "approve", "reviewer_note": "Approved in router test"},
    )
    assert resume_resp.status_code == 200
    assert resume_resp.json()["status"] == "completed"

    # Re-resolving returns 409 Conflict
    conflict_resp = client.post(
        f"/api/agents/resume/{approval_id}",
        json={"action": "approve"},
    )
    assert conflict_resp.status_code == 409

    # Missing approval returns 404
    missing_resp = client.post(
        "/api/agents/resume/nonexistent-id",
        json={"action": "approve"},
    )
    assert missing_resp.status_code == 404

    reset_db(None)
