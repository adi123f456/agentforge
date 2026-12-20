/**
 * TypeScript contract mirror of `backend/app/core/schemas.py`.
 * Keep fields and literal unions strictly synchronized with the Pydantic v2 models.
 */

export type ModelTier = 'small' | 'mid' | 'large';
export type DifficultyLevel = 'simple' | 'moderate' | 'complex';
export type MemoryType = 'short' | 'long' | 'summary';
export type ApprovalStatus = 'pending' | 'approved' | 'rejected' | 'edited';
export type TriggerType = 'webhook' | 'schedule' | 'manual' | 'event';

// ============================================================================
// Common Contracts
// ============================================================================

export interface ApiError {
  code: string;
  message: string;
  details: Record<string, unknown>;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  app: string;
  version: string;
  environment: string;
  database_backend: 'supabase' | 'memory';
  configured_providers: Record<string, boolean>;
  timestamp: string;
}

export interface LLMMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  name?: string | null;
  tool_call_id?: string | null;
}

export interface TokenUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface LLMRequest {
  tier: ModelTier;
  messages: LLMMessage[];
  temperature?: number;
  max_tokens?: number;
  json_mode?: boolean;
  model_override?: string | null;
  metadata?: Record<string, unknown>;
}

export interface LLMResponse {
  content: string;
  tier: ModelTier;
  provider: string;
  model: string;
  usage: TokenUsage;
  cost_usd: number;
  latency_ms: number;
  finish_reason?: string | null;
  raw_metadata: Record<string, unknown>;
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface UserProfile {
  id: string;
  email: string;
  display_name?: string | null;
  role: 'user' | 'admin';
  metadata: Record<string, unknown>;
}

// ============================================================================
// RAG Contracts
// ============================================================================

export interface DocumentResponse {
  id: string;
  user_id: string;
  filename: string;
  mime_type: string;
  file_size: number;
  page_count: number;
  status: 'processing' | 'ready' | 'failed';
  chunk_count: number;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface DocumentChunk {
  id: string;
  user_id: string;
  document_id: string;
  chunk_index: number;
  page_number: number;
  content: string;
  score?: number | null;
  embedding?: number[] | null;
  metadata: Record<string, unknown>;
}

export interface Citation {
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number;
  excerpt: string;
  score: number;
}

export interface GroundingResult {
  is_grounded: boolean;
  confidence: number;
  unsupported_claims: string[];
  rationale: string;
}

export interface RAGQueryRequest {
  query: string;
  document_ids?: string[] | null;
  top_k?: number;
  tier?: ModelTier;
  verify_grounding?: boolean;
}

export interface RAGQueryResponse {
  query: string;
  answer: string;
  citations: Citation[];
  grounding?: GroundingResult | null;
  model_tier: ModelTier;
  provider: string;
  usage: TokenUsage;
  cost_usd: number;
  latency_ms: number;
}

// ============================================================================
// ReAct & Tools Contracts
// ============================================================================

export interface ToolParameter {
  name: string;
  type: 'string' | 'integer' | 'number' | 'boolean' | 'object' | 'array';
  description: string;
  required: boolean;
  default?: unknown;
  enum?: unknown[] | null;
}

export interface ToolDefinition {
  name: string;
  description: string;
  parameters: ToolParameter[];
  requires_approval: boolean;
  category: string;
}

export interface ToolCallRecord {
  id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  output?: unknown;
  error?: string | null;
  requires_approval: boolean;
  approval_id?: string | null;
  latency_ms: number;
}

export interface AgentStep {
  step_index: number;
  thought: string;
  tool_call?: ToolCallRecord | null;
  observation?: string | null;
  is_final: boolean;
}

export interface AgentRunRequest {
  prompt: string;
  conversation_id?: string | null;
  tier?: ModelTier | null;
  max_steps?: number;
  enabled_tools?: string[] | null;
  stream?: boolean;
  metadata?: Record<string, unknown>;
}

export interface AgentRunResponse {
  run_id: string;
  conversation_id?: string | null;
  status: 'completed' | 'paused_for_approval' | 'failed';
  final_answer: string;
  steps: AgentStep[];
  pending_approval_id?: string | null;
  trace_id?: string | null;
  model_tier: ModelTier;
  usage: TokenUsage;
  cost_usd: number;
  latency_ms: number;
}

export interface SSEEvent {
  event: 'step' | 'tool_call' | 'token' | 'approval_required' | 'done' | 'error';
  data: Record<string, unknown>;
  id?: string | null;
}

// ============================================================================
// Router & Cost Contracts
// ============================================================================

export interface RouteDecision {
  difficulty: DifficultyLevel;
  selected_tier: ModelTier;
  provider: string;
  model: string;
  confidence: number;
  estimated_cost_usd: number;
  reason: string;
  fallback_chain: ModelTier[];
}

export interface CostEntry {
  id: string;
  user_id: string;
  trace_id?: string | null;
  tier: ModelTier;
  provider: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cost_usd: number;
  latency_ms: number;
  created_at: string;
}

export interface CostSummary {
  total_requests: number;
  total_tokens: number;
  total_cost_usd: number;
  baseline_large_cost_usd: number;
  estimated_savings_usd: number;
  by_tier: Record<string, number>;
  by_provider: Record<string, number>;
  requests_by_tier: Record<string, number>;
}

export interface ProviderHealth {
  provider: string;
  tier: ModelTier;
  model: string;
  configured: boolean;
  healthy: boolean;
  latency_ms?: number | null;
  error?: string | null;
}

// ============================================================================
// Observability Contracts
// ============================================================================

export interface SpanRecord {
  id: string;
  parent_id?: string | null;
  name: string;
  span_type: 'llm' | 'tool' | 'retrieval' | 'router' | 'guardrail' | 'workflow';
  status: 'ok' | 'error';
  start_time: string;
  end_time?: string | null;
  latency_ms: number;
  input_data: Record<string, unknown>;
  output_data: Record<string, unknown>;
  error?: string | null;
}

export interface TraceRecord {
  id: string;
  user_id: string;
  name: string;
  session_id?: string | null;
  input_summary: string;
  output_summary: string;
  status: 'ok' | 'error' | 'running';
  model_tier?: ModelTier | null;
  provider?: string | null;
  model?: string | null;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cost_usd: number;
  latency_ms: number;
  spans: SpanRecord[];
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface TraceFilter {
  status?: 'ok' | 'error' | 'running' | null;
  model_tier?: ModelTier | null;
  session_id?: string | null;
  search?: string | null;
  limit?: number;
  offset?: number;
}

export interface TraceSummary {
  total_traces: number;
  error_count: number;
  error_rate: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  total_tokens: number;
  total_cost_usd: number;
}

// ============================================================================
// Memory & HITL Contracts
// ============================================================================

export interface ConversationMessage {
  id: string;
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  tool_calls: ToolCallRecord[];
  created_at: string;
}

export interface ConversationRecord {
  id: string;
  user_id: string;
  title: string;
  messages: ConversationMessage[];
  model_tier: ModelTier;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface MemoryCreateRequest {
  content: string;
  memory_type?: MemoryType;
  conversation_id?: string | null;
  importance?: number;
  metadata?: Record<string, unknown>;
}

export interface MemoryItem {
  id: string;
  user_id: string;
  conversation_id?: string | null;
  memory_type: MemoryType;
  content: string;
  importance: number;
  similarity?: number | null;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface MemoryQueryRequest {
  query: string;
  memory_type?: MemoryType | null;
  top_k?: number;
}

export interface MemoryQueryResponse {
  query: string;
  items: MemoryItem[];
}

export interface ApprovalRecord {
  id: string;
  user_id: string;
  conversation_id?: string | null;
  tool_name: string;
  tool_args: Record<string, unknown>;
  reason: string;
  status: ApprovalStatus;
  paused_state: Record<string, unknown>;
  edited_args?: Record<string, unknown> | null;
  reviewer_note?: string | null;
  resolved_at?: string | null;
  created_at: string;
  updated_at: string;
}

export interface ApprovalActionRequest {
  action: 'approve' | 'reject' | 'edit';
  edited_args?: Record<string, unknown> | null;
  reviewer_note?: string | null;
}

// ============================================================================
// Evals & Debate Contracts
// ============================================================================

export interface EvalCase {
  id: string;
  input: string;
  expected_output: string;
  context?: string | null;
  tags: string[];
}

export interface EvalDataset {
  name: string;
  description: string;
  cases: EvalCase[];
}

export interface EvalScores {
  correctness: number;
  groundedness: number;
  relevance: number;
  overall: number;
}

export interface EvalCaseResult {
  case_id: string;
  input: string;
  expected_output: string;
  actual_output: string;
  scores: EvalScores;
  rationale: string;
  passed: boolean;
  latency_ms: number;
}

export interface EvalRunRequest {
  dataset_name: string;
  model_tier?: ModelTier;
  cases?: EvalCase[] | null;
  pass_threshold?: number;
}

export interface EvalRunResponse {
  id: string;
  user_id: string;
  dataset_name: string;
  model_tier: ModelTier;
  status: 'running' | 'completed' | 'failed';
  case_count: number;
  scores: EvalScores;
  results: EvalCaseResult[];
  summary: Record<string, unknown>;
  created_at: string;
}

export interface EvalTrendPoint {
  run_id: string;
  dataset_name: string;
  model_tier: ModelTier;
  overall: number;
  correctness: number;
  groundedness: number;
  created_at: string;
}

export interface DebateRequest {
  topic: string;
  rounds?: number;
  debater_tier?: ModelTier;
  judge_tier?: ModelTier;
  context?: string | null;
}

export interface DebateRound {
  round_number: number;
  proponent_argument: string;
  opponent_argument: string;
  synthesis_note: string;
}

export interface DebateVerdict {
  winner: 'proponent' | 'opponent' | 'draw';
  confidence: number;
  summary: string;
  key_strengths: string[];
  unresolved_risks: string[];
}

export interface DebateResponse {
  id: string;
  topic: string;
  rounds: DebateRound[];
  verdict: DebateVerdict;
  usage: TokenUsage;
  cost_usd: number;
  latency_ms: number;
}

// ============================================================================
// Automation & Leads Contracts
// ============================================================================

export interface WorkflowStep {
  id: string;
  name: string;
  action_type: 'llm' | 'tool' | 'webhook_call' | 'score_lead' | 'notify';
  config: Record<string, unknown>;
  max_retries: number;
}

export interface WorkflowDefinition {
  steps: WorkflowStep[];
  timeout_seconds: number;
}

export interface AutomationCreateRequest {
  name: string;
  description?: string;
  trigger_type: TriggerType;
  trigger_config?: Record<string, unknown>;
  steps?: WorkflowStep[];
  is_active?: boolean;
  webhook_secret?: string | null;
}

export interface AutomationRecord {
  id: string;
  user_id: string;
  name: string;
  description: string;
  trigger_type: TriggerType;
  trigger_config: Record<string, unknown>;
  steps: WorkflowStep[];
  is_active: boolean;
  webhook_secret?: string | null;
  created_at: string;
  updated_at: string;
}

export interface AutomationRunRecord {
  id: string;
  user_id: string;
  automation_id: string;
  idempotency_key: string;
  status: 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled';
  retry_count: number;
  max_retries: number;
  trigger_payload: Record<string, unknown>;
  step_outputs: Record<string, unknown>[];
  error?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
  created_at: string;
  updated_at: string;
}

export interface WebhookPayload {
  event: string;
  idempotency_key?: string | null;
  data: Record<string, unknown>;
}

export interface LeadRecord {
  id: string;
  user_id: string;
  name: string;
  email: string;
  company: string;
  role: string;
  source: string;
  notes: string;
  status: 'new' | 'qualified' | 'contacted' | 'converted' | 'disqualified';
  score?: number | null;
  tier?: 'hot' | 'warm' | 'cold' | null;
  score_reasons: string[];
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface LeadScoreResult {
  lead_id?: string | null;
  score: number;
  tier: 'hot' | 'warm' | 'cold';
  reasons: string[];
  recommended_action: string;
}
