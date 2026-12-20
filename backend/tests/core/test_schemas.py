"""Unit tests for canonical Pydantic v2 domain schemas in `app.core.schemas`."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.schemas import (
    AgentRunRequest,
    AgentRunResponse,
    AgentStep,
    ApiError,
    ApprovalActionRequest,
    ApprovalRecord,
    ApprovalStatus,
    AutomationCreateRequest,
    AutomationRecord,
    AutomationRunRecord,
    Citation,
    ConversationMessage,
    ConversationRecord,
    CostEntry,
    CostSummary,
    DebateRequest,
    DebateResponse,
    DebateRound,
    DebateVerdict,
    DifficultyLevel,
    DocumentChunk,
    DocumentResponse,
    EvalCase,
    EvalCaseResult,
    EvalDataset,
    EvalRunRequest,
    EvalRunResponse,
    EvalScores,
    EvalTrendPoint,
    GroundingResult,
    HealthResponse,
    LeadRecord,
    LeadScoreResult,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    MemoryCreateRequest,
    MemoryItem,
    MemoryQueryRequest,
    MemoryQueryResponse,
    MemoryType,
    ModelTier,
    PaginatedResponse,
    ProviderHealth,
    RAGQueryRequest,
    RAGQueryResponse,
    RouteDecision,
    SpanRecord,
    SSEEvent,
    TokenUsage,
    ToolCallRecord,
    ToolDefinition,
    ToolParameter,
    TraceFilter,
    TraceRecord,
    TraceSummary,
    TriggerType,
    UserProfile,
    WebhookPayload,
    WorkflowDefinition,
    WorkflowStep,
)


def test_common_and_llm_schema_roundtrip() -> None:
    err = ApiError(code="not_found", message="Missing item", details={"id": "123"})
    assert err.model_dump()["code"] == "not_found"

    health = HealthResponse(configured_providers={"groq": True, "nvidia_nim": False})
    assert health.status == "ok"
    assert health.database_backend == "memory"

    req = LLMRequest(
        tier=ModelTier.MID,
        messages=[LLMMessage(role="user", content="Hello")],
        temperature=0.3,
        max_tokens=256,
    )
    resp = LLMResponse(
        content="Hi!",
        tier=ModelTier.MID,
        provider="nvidia_nim",
        model="meta/llama-3.1-70b-instruct",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        cost_usd=0.00001,
        latency_ms=120.5,
    )
    assert req.tier == resp.tier
    assert resp.usage.total_tokens == 15

    page = PaginatedResponse[UserProfile](
        items=[UserProfile(id="u1", email="a@b.com")],
        total=1,
        limit=10,
        offset=0,
    )
    assert len(page.items) == 1


def test_rag_and_react_schemas() -> None:
    doc = DocumentResponse(user_id="u1", filename="report.pdf", page_count=4, chunk_count=12)
    chunk = DocumentChunk(user_id="u1", document_id=doc.id, chunk_index=0, page_number=1, content="text")
    citation = Citation(chunk_id=chunk.id, document_id=doc.id, filename=doc.filename, excerpt="text", score=0.9)
    grounding = GroundingResult(is_grounded=True, confidence=0.92, rationale="Supported")
    rag_req = RAGQueryRequest(query="What is revenue?", top_k=4)
    rag_resp = RAGQueryResponse(query=rag_req.query, answer="Revenue grew [1].", citations=[citation], grounding=grounding)
    assert rag_resp.grounding is not None and rag_resp.grounding.is_grounded

    tool = ToolDefinition(
        name="search_docs",
        description="Search uploaded documents",
        parameters=[ToolParameter(name="query", type="string", description="Search query")],
    )
    call = ToolCallRecord(tool_name=tool.name, arguments={"query": "revenue"}, output={"hits": 2})
    step = AgentStep(step_index=0, thought="Search docs", tool_call=call, observation="2 hits", is_final=False)
    run_req = AgentRunRequest(prompt="Summarize Q4", max_steps=4)
    run_resp = AgentRunResponse(conversation_id="c1", final_answer="Done", steps=[step])
    event = SSEEvent(event="step", data=step.model_dump(mode="json"))
    assert run_req.max_steps == 4
    assert run_resp.steps[0].tool_call.tool_name == "search_docs"
    assert event.event == "step"


def test_router_observability_memory_hitl_schemas() -> None:
    route = RouteDecision(
        difficulty=DifficultyLevel.COMPLEX,
        selected_tier=ModelTier.LARGE,
        provider="anthropic",
        model="claude-3-5-sonnet-latest",
        confidence=0.88,
        reason="Multi-step reasoning",
        fallback_chain=[ModelTier.MID, ModelTier.SMALL],
    )
    assert route.selected_tier == ModelTier.LARGE

    cost = CostEntry(user_id="u1", tier=ModelTier.SMALL, provider="groq", model="llama-3.1-8b-instant", total_tokens=100)
    summary = CostSummary(total_requests=1, total_tokens=100, total_cost_usd=cost.cost_usd)
    phealth = ProviderHealth(provider="groq", tier=ModelTier.SMALL, model="llama-3.1-8b-instant", configured=True, healthy=True)
    assert summary.total_requests == 1 and phealth.healthy

    span = SpanRecord(name="llm_call", span_type="llm", latency_ms=55.0)
    trace = TraceRecord(user_id="u1", name="agent_run", spans=[span], latency_ms=60.0)
    tfilter = TraceFilter(status="ok", limit=20)
    tsummary = TraceSummary(total_traces=1, avg_latency_ms=60.0, p95_latency_ms=60.0)
    assert trace.spans[0].name == "llm_call"
    assert tfilter.limit == 20 and tsummary.total_traces == 1

    conv = ConversationRecord(user_id="u1", messages=[ConversationMessage(role="user", content="Hi")])
    mem_req = MemoryCreateRequest(content="Prefers concise answers", memory_type=MemoryType.LONG)
    mem_item = MemoryItem(user_id="u1", content=mem_req.content, memory_type=mem_req.memory_type, similarity=0.95)
    mq = MemoryQueryResponse(query=MemoryQueryRequest(query="style").query, items=[mem_item])
    approval = ApprovalRecord(user_id="u1", conversation_id=conv.id, tool_name="send_email", status=ApprovalStatus.PENDING)
    action = ApprovalActionRequest(action="edit", edited_args={"to": "user@example.com"})
    assert mq.items[0].memory_type == MemoryType.LONG
    assert approval.status == ApprovalStatus.PENDING and action.action == "edit"


def test_evals_debate_automation_leads_schemas() -> None:
    case = EvalCase(input="2+2?", expected_output="4")
    dataset = EvalDataset(name="math", cases=[case])
    scores = EvalScores(correctness=1.0, groundedness=1.0, relevance=1.0, overall=1.0)
    result = EvalCaseResult(case_id=case.id, input=case.input, expected_output="4", actual_output="4", scores=scores, passed=True)
    eval_req = EvalRunRequest(dataset_name=dataset.name, cases=[case])
    eval_resp = EvalRunResponse(user_id="u1", dataset_name=eval_req.dataset_name, model_tier=ModelTier.SMALL, case_count=1, scores=scores, results=[result])
    trend = EvalTrendPoint(
        run_id=eval_resp.id,
        dataset_name="math",
        model_tier=ModelTier.SMALL,
        overall=1.0,
        correctness=1.0,
        groundedness=1.0,
        created_at=eval_resp.created_at,
    )
    assert trend.overall == 1.0

    debate_req = DebateRequest(topic="SQL vs NoSQL", rounds=2)
    d_round = DebateRound(round_number=1, proponent_argument="ACID", opponent_argument="Scale")
    verdict = DebateVerdict(winner="draw", confidence=0.7, summary="Context dependent")
    debate_resp = DebateResponse(topic=debate_req.topic, rounds=[d_round], verdict=verdict)
    assert debate_resp.verdict.winner == "draw"

    wf_step = WorkflowStep(name="score", action_type="score_lead")
    wf = WorkflowDefinition(steps=[wf_step])
    auto_req = AutomationCreateRequest(name="Lead Intake", trigger_type=TriggerType.WEBHOOK, steps=wf.steps)
    auto = AutomationRecord(user_id="u1", name=auto_req.name, trigger_type=auto_req.trigger_type, steps=auto_req.steps)
    run = AutomationRunRecord(user_id="u1", automation_id=auto.id, idempotency_key="idem-1")
    webhook = WebhookPayload(event="lead.created", idempotency_key="idem-1", data={"email": "x@y.com"})
    lead = LeadRecord(user_id="u1", name="Ada", email="ada@example.com", score=91.0, tier="hot")
    lead_score = LeadScoreResult(lead_id=lead.id, score=91.0, tier="hot", reasons=["Decision maker"])
    assert run.idempotency_key == webhook.idempotency_key
    assert lead_score.tier == "hot"


def test_schema_validation_rejects_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        RAGQueryRequest(query="", top_k=5)
    with pytest.raises(ValidationError):
        GroundingResult(is_grounded=True, confidence=1.5)
    with pytest.raises(ValidationError):
        LeadRecord(user_id="u1", name="Bad", email="bad@example.com", score=150.0)
