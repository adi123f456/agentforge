"""Single source of truth Pydantic v2 schemas for all AgentForge domains.

Every backend router, service, database helper, and LLM structured call should
import contracts from this module. The TypeScript definitions in
`frontend/src/types/api.ts` mirror these models field-for-field so backend and
frontend stay strictly aligned across parallel Stage 1 development.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Generic, Literal, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id() -> str:
    """Generate a string UUID4 identifier."""
    return str(uuid4())


T = TypeVar("T")


# ============================================================================
# Common Contracts
# ============================================================================


class ApiError(BaseModel):
    """Standardized error envelope returned by API endpoints."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Service health check payload."""

    status: Literal["ok", "degraded"] = "ok"
    app: str = "AgentForge API"
    version: str = "0.1.0"
    environment: str = "development"
    database_backend: Literal["supabase", "memory"] = "memory"
    configured_providers: dict[str, bool] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)


class ModelTier(str, Enum):
    """Logical LLM routing tiers backed by concrete providers."""

    SMALL = "small"  # Groq
    MID = "mid"  # NVIDIA NIM
    LARGE = "large"  # Anthropic Claude


class LLMMessage(BaseModel):
    """Single chat message passed to the unified LLM abstraction."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None
    tool_call_id: str | None = None


class TokenUsage(BaseModel):
    """Normalized token accounting returned by LLM providers."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class LLMRequest(BaseModel):
    """Provider-agnostic LLM generation request."""

    tier: ModelTier = ModelTier.SMALL
    messages: list[LLMMessage] = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    json_mode: bool = False
    model_override: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Provider-agnostic LLM generation result with cost and latency metadata."""

    content: str
    tier: ModelTier
    provider: str
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    finish_reason: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class PaginatedResponse(BaseModel, Generic[T]):
    """Generic envelope for paginated collection endpoints."""

    items: list[T] = Field(default_factory=list)
    total: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1)
    offset: int = Field(default=0, ge=0)


class UserProfile(BaseModel):
    """Authenticated user identity resolved by `app.core.auth`."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    display_name: str | None = None
    role: Literal["user", "admin"] = "user"
    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================================
# RAG Contracts
# ============================================================================


class DocumentResponse(BaseModel):
    """Metadata for an ingested RAG document."""

    id: str = Field(default_factory=new_id)
    user_id: str
    filename: str
    mime_type: str = "application/pdf"
    file_size: int = Field(default=0, ge=0)
    page_count: int = Field(default=0, ge=0)
    status: Literal["processing", "ready", "failed"] = "ready"
    chunk_count: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class DocumentChunk(BaseModel):
    """Indexed text segment linked to a source document and page number."""

    id: str = Field(default_factory=new_id)
    user_id: str
    document_id: str
    chunk_index: int = Field(ge=0)
    page_number: int = Field(default=1, ge=1)
    content: str
    score: float | None = None
    embedding: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """Inline citation tying a generated answer statement to a chunk."""

    chunk_id: str
    document_id: str
    filename: str = ""
    page_number: int = Field(default=1, ge=1)
    excerpt: str
    score: float = Field(default=0.0, ge=0.0)


class GroundingResult(BaseModel):
    """Hallucination/grounding check verifying answer support against citations."""

    is_grounded: bool
    confidence: float = Field(ge=0.0, le=1.0)
    unsupported_claims: list[str] = Field(default_factory=list)
    rationale: str = ""


class RAGQueryRequest(BaseModel):
    """Hybrid retrieval + grounded synthesis query payload."""

    query: str = Field(min_length=1)
    document_ids: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    tier: ModelTier = ModelTier.SMALL
    verify_grounding: bool = True


class RAGQueryResponse(BaseModel):
    """Answer synthesized from retrieved chunks with citations and grounding."""

    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    grounding: GroundingResult | None = None
    model_tier: ModelTier = ModelTier.SMALL
    provider: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


# ============================================================================
# ReAct & Tools Contracts
# ============================================================================


class ToolParameter(BaseModel):
    """JSON-schema style parameter definition for an agent tool."""

    name: str
    type: Literal["string", "integer", "number", "boolean", "object", "array"] = "string"
    description: str
    required: bool = True
    default: Any = None
    enum: list[Any] | None = None


class ToolDefinition(BaseModel):
    """Declarative metadata for a callable ReAct agent tool."""

    name: str
    description: str
    parameters: list[ToolParameter] = Field(default_factory=list)
    requires_approval: bool = False
    category: str = "general"


class ToolCallRecord(BaseModel):
    """Execution record of a single tool invocation."""

    id: str = Field(default_factory=new_id)
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    error: str | None = None
    requires_approval: bool = False
    approval_id: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class AgentStep(BaseModel):
    """Single Thought-Action-Observation step inside a ReAct run."""

    step_index: int = Field(ge=0)
    thought: str
    tool_call: ToolCallRecord | None = None
    observation: str | None = None
    is_final: bool = False


class AgentRunRequest(BaseModel):
    """Request payload to execute a ReAct agent session."""

    prompt: str = Field(min_length=1)
    conversation_id: str | None = None
    tier: ModelTier | None = None
    max_steps: int = Field(default=6, ge=1, le=20)
    enabled_tools: list[str] | None = None
    stream: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentRunResponse(BaseModel):
    """Final output and trace of a ReAct agent execution."""

    run_id: str = Field(default_factory=new_id)
    conversation_id: str | None = None
    status: Literal["completed", "paused_for_approval", "failed"] = "completed"
    final_answer: str = ""
    steps: list[AgentStep] = Field(default_factory=list)
    pending_approval_id: str | None = None
    trace_id: str | None = None
    model_tier: ModelTier = ModelTier.SMALL
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class SSEEvent(BaseModel):
    """Server-Sent Event envelope streamed during live agent runs."""

    event: Literal["step", "tool_call", "token", "approval_required", "done", "error"]
    data: dict[str, Any] = Field(default_factory=dict)
    id: str | None = None


# ============================================================================
# Router & Cost Contracts
# ============================================================================


class DifficultyLevel(str, Enum):
    """Task complexity buckets used by the semantic/cost router."""

    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class RouteDecision(BaseModel):
    """Routing decision mapping a prompt to a model tier and provider."""

    difficulty: DifficultyLevel
    selected_tier: ModelTier
    provider: str
    model: str
    confidence: float = Field(ge=0.0, le=1.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    reason: str
    fallback_chain: list[ModelTier] = Field(default_factory=list)


class CostEntry(BaseModel):
    """Recorded LLM spend entry for cost analytics."""

    id: str = Field(default_factory=new_id)
    user_id: str
    trace_id: str | None = None
    tier: ModelTier
    provider: str
    model: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    created_at: datetime = Field(default_factory=utc_now)


class CostSummary(BaseModel):
    """Aggregated token and USD spend breakdown."""

    total_requests: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    baseline_large_cost_usd: float = Field(default=0.0, ge=0.0)
    estimated_savings_usd: float = Field(default=0.0, ge=0.0)
    by_tier: dict[str, float] = Field(default_factory=dict)
    by_provider: dict[str, float] = Field(default_factory=dict)
    requests_by_tier: dict[str, int] = Field(default_factory=dict)


class ProviderHealth(BaseModel):
    """Operational availability snapshot for a configured LLM provider."""

    provider: str
    tier: ModelTier
    model: str
    configured: bool
    healthy: bool
    latency_ms: float | None = None
    error: str | None = None


# ============================================================================
# Observability Contracts
# ============================================================================


class SpanRecord(BaseModel):
    """Nested timing and token span inside a trace."""

    id: str = Field(default_factory=new_id)
    parent_id: str | None = None
    name: str
    span_type: Literal["llm", "tool", "retrieval", "router", "guardrail", "workflow"] = "llm"
    status: Literal["ok", "error"] = "ok"
    start_time: datetime = Field(default_factory=utc_now)
    end_time: datetime | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    input_data: dict[str, Any] = Field(default_factory=dict)
    output_data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class TraceRecord(BaseModel):
    """End-to-end observability trace persisted to Postgres and optional Langfuse."""

    id: str = Field(default_factory=new_id)
    user_id: str
    name: str
    session_id: str | None = None
    input_summary: str = ""
    output_summary: str = ""
    status: Literal["ok", "error", "running"] = "ok"
    model_tier: ModelTier | None = None
    provider: str | None = None
    model: str | None = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    spans: list[SpanRecord] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class TraceFilter(BaseModel):
    """Query filters for searching observability traces."""

    status: Literal["ok", "error", "running"] | None = None
    model_tier: ModelTier | None = None
    session_id: str | None = None
    search: str | None = None
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0)


class TraceSummary(BaseModel):
    """Aggregate KPI snapshot computed across filtered traces."""

    total_traces: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_latency_ms: float = Field(default=0.0, ge=0.0)
    p95_latency_ms: float = Field(default=0.0, ge=0.0)
    total_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)


# ============================================================================
# Memory & HITL Contracts
# ============================================================================


class ConversationMessage(BaseModel):
    """Persisted message entry inside a conversation thread."""

    id: str = Field(default_factory=new_id)
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class ConversationRecord(BaseModel):
    """Persistent multi-turn conversation record."""

    id: str = Field(default_factory=new_id)
    user_id: str
    title: str = "New Conversation"
    messages: list[ConversationMessage] = Field(default_factory=list)
    model_tier: ModelTier = ModelTier.SMALL
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class MemoryType(str, Enum):
    """Memory persistence scopes stored in `memories`."""

    SHORT = "short"
    LONG = "long"
    SUMMARY = "summary"


class MemoryCreateRequest(BaseModel):
    """Request payload to persist a semantic memory entry."""

    content: str = Field(min_length=1)
    memory_type: MemoryType = MemoryType.LONG
    conversation_id: str | None = None
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryItem(BaseModel):
    """Stored memory entry with optional retrieval similarity score."""

    id: str = Field(default_factory=new_id)
    user_id: str
    conversation_id: str | None = None
    memory_type: MemoryType = MemoryType.LONG
    content: str
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    similarity: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class MemoryQueryRequest(BaseModel):
    """Semantic similarity lookup against user memories."""

    query: str = Field(min_length=1)
    memory_type: MemoryType | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class MemoryQueryResponse(BaseModel):
    """Ranked list of memories matching a query."""

    query: str
    items: list[MemoryItem] = Field(default_factory=list)


class ApprovalStatus(str, Enum):
    """Lifecycle states of a Human-in-the-Loop approval gate."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EDITED = "edited"


class ApprovalRecord(BaseModel):
    """Paused tool invocation awaiting human review."""

    id: str = Field(default_factory=new_id)
    user_id: str
    conversation_id: str | None = None
    tool_name: str
    tool_args: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    status: ApprovalStatus = ApprovalStatus.PENDING
    paused_state: dict[str, Any] = Field(default_factory=dict)
    edited_args: dict[str, Any] | None = None
    reviewer_note: str | None = None
    resolved_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ApprovalActionRequest(BaseModel):
    """Reviewer decision resolving a pending HITL approval."""

    action: Literal["approve", "reject", "edit"]
    edited_args: dict[str, Any] | None = None
    reviewer_note: str | None = None


# ============================================================================
# Evals & Debate Contracts
# ============================================================================


class EvalCase(BaseModel):
    """Single prompt/expectation pair inside an evaluation dataset."""

    id: str = Field(default_factory=new_id)
    input: str
    expected_output: str = ""
    context: str | None = None
    tags: list[str] = Field(default_factory=list)


class EvalDataset(BaseModel):
    """Named collection of evaluation test cases."""

    name: str
    description: str = ""
    cases: list[EvalCase] = Field(default_factory=list)


class EvalScores(BaseModel):
    """Normalized quality metrics produced by an evaluation judge."""

    correctness: float = Field(default=0.0, ge=0.0, le=1.0)
    groundedness: float = Field(default=0.0, ge=0.0, le=1.0)
    relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    overall: float = Field(default=0.0, ge=0.0, le=1.0)


class EvalCaseResult(BaseModel):
    """Evaluation outcome for a single dataset case."""

    case_id: str
    input: str
    expected_output: str
    actual_output: str
    scores: EvalScores
    rationale: str = ""
    passed: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)


class EvalRunRequest(BaseModel):
    """Trigger payload to evaluate a dataset against a selected model tier."""

    dataset_name: str
    model_tier: ModelTier = ModelTier.SMALL
    cases: list[EvalCase] | None = None
    pass_threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class EvalRunResponse(BaseModel):
    """Completed evaluation run including aggregate scores and per-case details."""

    id: str = Field(default_factory=new_id)
    user_id: str
    dataset_name: str
    model_tier: ModelTier
    status: Literal["running", "completed", "failed"] = "completed"
    case_count: int = Field(default=0, ge=0)
    scores: EvalScores = Field(default_factory=EvalScores)
    results: list[EvalCaseResult] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class EvalTrendPoint(BaseModel):
    """Historical score point plotted on the evaluation trend chart."""

    run_id: str
    dataset_name: str
    model_tier: ModelTier
    overall: float = Field(ge=0.0, le=1.0)
    correctness: float = Field(ge=0.0, le=1.0)
    groundedness: float = Field(ge=0.0, le=1.0)
    created_at: datetime


class DebateRequest(BaseModel):
    """Request to run a structured multi-agent debate with a judge verdict."""

    topic: str = Field(min_length=1)
    rounds: int = Field(default=2, ge=1, le=5)
    debater_tier: ModelTier = ModelTier.SMALL
    judge_tier: ModelTier = ModelTier.MID
    context: str | None = None


class DebateRound(BaseModel):
    """One round of advocate, critic, and rebuttal arguments."""

    round_number: int = Field(ge=1)
    proponent_argument: str
    opponent_argument: str
    synthesis_note: str = ""


class DebateVerdict(BaseModel):
    """Structured final judgment rendered at the conclusion of a debate."""

    winner: Literal["proponent", "opponent", "draw"]
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str
    key_strengths: list[str] = Field(default_factory=list)
    unresolved_risks: list[str] = Field(default_factory=list)


class DebateResponse(BaseModel):
    """Full transcript and judge verdict returned by the debate engine."""

    id: str = Field(default_factory=new_id)
    topic: str
    rounds: list[DebateRound] = Field(default_factory=list)
    verdict: DebateVerdict
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


# ============================================================================
# Automation & Leads Contracts
# ============================================================================


class TriggerType(str, Enum):
    """Supported triggers that kick off an automation workflow."""

    WEBHOOK = "webhook"
    SCHEDULE = "schedule"
    MANUAL = "manual"
    EVENT = "event"


class WorkflowStep(BaseModel):
    """Single declarative step inside an automation workflow."""

    id: str = Field(default_factory=new_id)
    name: str
    action_type: Literal["llm", "tool", "webhook_call", "score_lead", "notify"]
    config: dict[str, Any] = Field(default_factory=dict)
    max_retries: int = Field(default=2, ge=0, le=5)


class WorkflowDefinition(BaseModel):
    """Composable list of steps executed sequentially by the workflow engine."""

    steps: list[WorkflowStep] = Field(default_factory=list)
    timeout_seconds: int = Field(default=60, ge=1, le=600)


class AutomationCreateRequest(BaseModel):
    """Payload to register a new automation workflow."""

    name: str = Field(min_length=1)
    description: str = ""
    trigger_type: TriggerType = TriggerType.MANUAL
    trigger_config: dict[str, Any] = Field(default_factory=dict)
    steps: list[WorkflowStep] = Field(default_factory=list)
    is_active: bool = True
    webhook_secret: str | None = None


class AutomationRecord(BaseModel):
    """Persisted automation workflow configuration."""

    id: str = Field(default_factory=new_id)
    user_id: str
    name: str
    description: str = ""
    trigger_type: TriggerType
    trigger_config: dict[str, Any] = Field(default_factory=dict)
    steps: list[WorkflowStep] = Field(default_factory=list)
    is_active: bool = True
    webhook_secret: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class AutomationRunRecord(BaseModel):
    """Idempotent execution history entry for an automation workflow."""

    id: str = Field(default_factory=new_id)
    user_id: str
    automation_id: str
    idempotency_key: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"] = "queued"
    retry_count: int = Field(default=0, ge=0)
    max_retries: int = Field(default=3, ge=0)
    trigger_payload: dict[str, Any] = Field(default_factory=dict)
    step_outputs: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class WebhookPayload(BaseModel):
    """Incoming webhook body with optional idempotency key."""

    event: str = "manual.trigger"
    idempotency_key: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class LeadRecord(BaseModel):
    """Lead capture record enriched with optional AI qualification score."""

    id: str = Field(default_factory=new_id)
    user_id: str
    name: str
    email: str
    company: str = ""
    role: str = ""
    source: str = "manual"
    notes: str = ""
    status: Literal["new", "qualified", "contacted", "converted", "disqualified"] = "new"
    score: float | None = Field(default=None, ge=0.0, le=100.0)
    tier: Literal["hot", "warm", "cold"] | None = None
    score_reasons: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class LeadScoreResult(BaseModel):
    """Structured qualification output produced by the lead scoring agent."""

    lead_id: str | None = None
    score: float = Field(ge=0.0, le=100.0)
    tier: Literal["hot", "warm", "cold"]
    reasons: list[str] = Field(default_factory=list)
    recommended_action: str = ""
